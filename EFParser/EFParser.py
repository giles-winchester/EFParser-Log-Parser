import regex as re
import os
import pandas as pd
from datetime import datetime

from EFParser import config
from EFParser.caching_module.parsing_cache import ParsingCache
from EFParser.correction_module.correction_module import CorrectionModule
from EFParser.query_module.example_generate import ExampleGenerate
from EFParser.query_module.model import LLMQuery
from evaluation.settings import benchmark_settings


def generate_logformat_regex(logformat):
    """ Function to generate regular expression to split log messages
    """
    headers = []
    splitters = re.split(r'(<[^<>]+>)', logformat)
    regex = ''
    for k in range(len(splitters)):
        if k % 2 == 0:
            splitter = re.sub(' +', '\\\s+', splitters[k])
            regex += splitter
        else:
            header = splitters[k].strip('<').strip('>')
            regex += '(?P<%s>.*?)' % header
            headers.append(header)
    regex = re.compile('^' + regex + '$')
    return headers, regex


def log_to_dataframe(log_file, regex, headers):
    """ Function to transform log file to dataframe
    """
    log_messages = []
    linecount = 0
    with open(log_file, 'r') as fin:
        for line in fin.readlines():
            try:
                match = regex.search(line.strip())
                message = [match.group(header) for header in headers]
                log_messages.append(message)
                linecount += 1
            except Exception as e:
                pass
    logdf = pd.DataFrame(log_messages, columns=headers)
    logdf.insert(0, 'LineId', None)
    logdf['LineId'] = [i + 1 for i in range(linecount)]
    return logdf

def preprocess_log_for_query(log, regexes):
    for currentRex in regexes:
        log = re.sub(currentRex, "<*>", log)
    return log

class EFParser:
    def __init__(self, log_format):
        self.df_log = None
        self.log_format = log_format
        self.example_generate_model = ExampleGenerate()
        self.cache_model = ParsingCache(config.model, config.base_url, config.api_key, config.merge_threshold, config.use_parsing_cache_correcting)
        self.llm_infer_model = LLMQuery(config.model, config.base_url, config.api_key)
        self.correction_model = CorrectionModule(config.model, config.api_key, config.base_url, config.use_format_check, config.use_overspecific_check, config.use_overgeneral_check)
        self.total_query_times = 0
        self.total_tokens_consumed = 0
        self.in_path = "./dataset"
        self.out_path = "./result"

    def load_data(self, dataset):
        csv_path = os.path.join(self.in_path, dataset, dataset+'_full.log_structured.csv')
        print(csv_path)
        if os.path.exists(csv_path):
            self.df_log = pd.read_csv(csv_path)
            self.df_log.loc[:, "Content"] = self.df_log.apply(lambda row: preprocess_log_for_query(row["Content"], benchmark_settings[dataset]["regex"]), axis=1)
        else:
            headers, regex = generate_logformat_regex(self.log_format)
            self.df_log = log_to_dataframe(os.path.join(self.in_path, dataset), regex, headers)
            self.df_log.loc[:, "Content"] = self.df_log.apply(lambda row: preprocess_log_for_query(row["Content"], benchmark_settings[dataset]["regex"]), axis=1)

    def parse(self, dataset):
        print('Parsing file: ' + os.path.join(self.in_path, dataset))
        start_time = datetime.now()
        output_path = os.path.join(self.out_path,
            config.model, dataset)

        result_logs = os.path.join(output_path, f"{dataset}.log_structured.csv")
        result_templates = os.path.join(output_path, f"{dataset}.log_templates.csv")

        if os.path.exists(result_logs):
            os.remove(result_logs)
        if os.path.exists(result_templates):
            os.remove(result_templates)
        if not os.path.exists(output_path):
            os.makedirs(output_path)
        self.load_data(dataset)

        log_messages = []
        log_templates = []
        idx = 0

        total_line = len(self.df_log)

        while idx < total_line:
            self.example_generate_model.add_new_log(self.df_log.iloc[idx]['Content'], idx)
            idx += 1

        idx = 0

        while idx < total_line:
            self.process_one_log(self.df_log.iloc[idx]['Content'], idx, log_messages, log_templates, total_line)
            idx += 1

        self.total_query_times = self.llm_infer_model.total_query_times + self.cache_model.total_query_times + self.correction_model.overspecific_correction_helper.total_query_times
        self.total_tokens_consumed = self.llm_infer_model.total_consumed_tokens + self.cache_model.total_consumed_tokens + self.correction_model.overspecific_correction_helper.total_consumed_tokens

        self.save_result(output_path, dataset, log_messages, log_templates)

        print('Parsing done. [Time taken: {!s}]'.format(datetime.now() - start_time))
        print(f"Final total query times = {self.total_query_times}")
        print(f"Final total tokens consumed = {self.total_tokens_consumed}")

    def process_one_log(self, log: str, log_idx: int, log_messages, log_templates, total_line) -> None:
        result = self.cache_model.match(log)

        if result[0] == "NoMatch":
            log_examples = self.example_generate_model.get_examples(self.df_log.iloc[log_idx]['Content'], self.df_log)

            print("===========================================")
            print(f"Line-{log_idx}/{total_line}: No match. {log}")

            new_template = self.correction_model.check(log, self.llm_infer_model.parse_one_log(log, log_examples), len(log_examples))
            processed_new_template, template_idx = self.cache_model.add_template(log, new_template)

            print("queried_new_template: ", processed_new_template)
            print("===========================================")

            log_messages.append((log, log_idx))
            log_templates.append((template_idx, log_idx))
        else:
            log_messages.append((log, log_idx))
            log_templates.append((result[1], log_idx))

    def save_result(self, output_path, dataset, log_messages, log_templates):
        output_file_path = os.path.join(output_path, f"{dataset}_full.log_structured.csv")
        output_template_path = os.path.join(output_path, f"{dataset}_full.log_templates.csv")

        total_len = len(log_messages)
        line_ids = range(1, total_len + 1)
        event_ids = [''] * total_len
        log_contents = [''] * total_len
        event_templates = [''] * total_len
        templates_set = []

        print("start writing log structured csv.")

        for (log_message, log_template) in zip(log_messages, log_templates):
            log, log_idx_a = log_message[0], log_message[1]
            template_idx, log_idx_b = log_template[0], log_template[1]
            log_idx_a, log_idx_b = int(log_idx_a), int(log_idx_b)
            template = self.cache_model.cache_tree.template_list[int(template_idx)]

            if log_idx_a != log_idx_b:
                print(f"Error in line: {log_idx_a} {log_idx_b}")
                return

            if template in templates_set:
                template_idx = templates_set.index(template) + 1
            else:
                templates_set.append(template)
                template_idx = len(templates_set)

            log_contents[log_idx_a] = log
            event_ids[log_idx_a] = template_idx
            event_templates[log_idx_a] = template

        print("end writing log structured csv.")

        df = pd.DataFrame(
            {'LineId': line_ids, 'EventId': event_ids, 'Content': log_contents, 'EventTemplate': event_templates})
        df.to_csv(output_file_path, index=False)

        template_ids = [f"E{i + 1}" for i in range(len(templates_set))]
        df = pd.DataFrame({'EventId': template_ids, 'EventTemplate': templates_set})
        df.to_csv(output_template_path, index=False)

