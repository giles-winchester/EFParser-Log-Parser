import regex as re
import csv
import os
from array import array
from collections import Counter
from datetime import datetime

import pandas as pd

from EFParser import config, llm_call
from EFParser.caching_module import cache_tree
from EFParser.caching_module.parsing_cache import ParsingCache
from EFParser.correction_module.correction_module import CorrectionModule
from EFParser.log_store import LogStore
from EFParser.query_module.example_generate import ExampleGenerate
from EFParser.query_module.model import LLMQuery
from evaluation.settings import benchmark_settings


def generate_logformat_regex(logformat, token_fields=()):
    """ Function to generate regular expression to split log messages

    Fields named in `token_fields` match one run of non-space characters instead of `.*?`.
    Each lazy `.*?` field followed by `\s+` multiplies the ways a line that does not match
    can be split, so a long line with many such fields can backtrack for hours.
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
            regex += ('(?P<%s>\\S+)' if header in token_fields else '(?P<%s>.*?)') % header
            headers.append(header)
    regex = re.compile('^' + regex + '$')
    return headers, regex


# surrogateescape decodes each invalid UTF-8 byte to a lone surrogate U+DC80..U+DCFF.
INVALID_UTF8 = re.compile(r'[\udc80-\udcff]')

# Seconds the log-format regex may spend on one line before the line is skipped. A line that
# matches takes microseconds; this only stops a runaway backtrack on a line that does not.
FORMAT_REGEX_TIMEOUT = 1.0


def iter_log_contents(log_file, regex, skipped):
    """ Yield the Content field of each line of a raw log file, in order, one line at a time.

    Lines that do not match the log format are skipped, as before. Lines that are not
    valid UTF-8 are skipped too (reading the whole file used to raise on the first one), and
    so are lines the format regex gives up on after FORMAT_REGEX_TIMEOUT seconds.
    `skipped` counts each by reason.
    """
    with open(log_file, 'r', encoding='utf-8', errors='surrogateescape') as fin:
        for line in fin:
            if not line.isascii() and INVALID_UTF8.search(line):
                skipped["not utf-8"] += 1
                continue
            try:
                match = regex.search(line.strip(), timeout=FORMAT_REGEX_TIMEOUT)
            except TimeoutError:
                skipped["format regex timed out"] += 1
                continue
            if not match:
                skipped["does not match format"] += 1
                continue
            yield match.group('Content')


def preprocess_log_for_query(log, regexes):
    for currentRex in regexes:
        log = re.sub(currentRex, "<*>", log)
    return log

class EFParser:
    def __init__(self, log_format):
        self.log_format = log_format
        self.example_generate_model = ExampleGenerate()
        self.cache_model = ParsingCache(config.model, config.base_url, config.api_key, config.merge_threshold, config.use_parsing_cache_correcting)
        self.llm_infer_model = LLMQuery(config.model, config.base_url, config.api_key)
        self.correction_model = CorrectionModule(config.model, config.api_key, config.base_url, config.use_format_check, config.use_overspecific_check, config.use_overgeneral_check)
        self.total_query_times = 0
        self.total_tokens_consumed = 0
        self.in_path = "./dataset"
        self.out_path = "./result"
        self.log_store = None
        # Template index per text, for templates the cache's tree cannot hold (see process_one_log).
        self.unmatched_templates = {}

    def iter_contents(self, dataset):
        """ Yield each line's preprocessed Content, in order, without holding the input in memory. """
        regexes = benchmark_settings[dataset]["regex"]
        csv_path = os.path.join(self.in_path, dataset, dataset+'_full.log_structured.csv')
        print(csv_path)
        if os.path.exists(csv_path):
            for chunk in pd.read_csv(csv_path, usecols=["Content"], dtype={"Content": str},
                                     keep_default_na=False, chunksize=100_000):
                for content in chunk["Content"]:
                    yield preprocess_log_for_query(content, regexes)
        else:
            _, regex = generate_logformat_regex(
                self.log_format, benchmark_settings[dataset].get("token_fields", ()))
            skipped = Counter()
            for content in iter_log_contents(os.path.join(self.in_path, dataset), regex, skipped):
                yield preprocess_log_for_query(content, regexes)
            if skipped:
                print(f"Skipped lines: {dict(skipped)}")

    def load_data(self, dataset, store_path):
        """ Write every line's content to a LogStore and index it for demonstration selection. """
        self.log_store = LogStore(store_path)
        for content in self.iter_contents(dataset):
            self.example_generate_model.add_new_log(content, len(self.log_store))
            self.log_store.append(content)
        self.log_store.finish()

    def parse(self, dataset):
        print('Parsing file: ' + os.path.join(self.in_path, dataset))
        start_time = datetime.now()
        output_path = os.path.join(self.out_path,
            config.model, dataset)

        result_logs = os.path.join(output_path, f"{dataset}.log_structured.csv")
        result_templates = os.path.join(output_path, f"{dataset}.log_templates.csv")
        # One JSON line per LLM call that failed every attempt: step, reasons, prompt, log.
        llm_failures = os.path.join(output_path, f"{dataset}.llm_failures.jsonl")

        for old in (result_logs, result_templates, llm_failures):
            if os.path.exists(old):
                os.remove(old)
        if not os.path.exists(output_path):
            os.makedirs(output_path)

        llm_call.set_failure_log(llm_failures)
        try:
            self.load_data(dataset, os.path.join(output_path, f".{dataset}.contents"))
            total_line = len(self.log_store)

            # The template index each line was assigned, in line order (4 bytes a line).
            # Signed: the cache can return -1 for an empty or all-<*> template.
            template_ids = array("i")
            for idx, log in enumerate(self.log_store):
                template_ids.append(self.process_one_log(log, idx, total_line))

            self.total_query_times = self.llm_infer_model.total_query_times + self.cache_model.total_query_times + self.correction_model.overspecific_correction_helper.total_query_times
            self.total_tokens_consumed = self.llm_infer_model.total_consumed_tokens + self.cache_model.total_consumed_tokens + self.correction_model.overspecific_correction_helper.total_consumed_tokens

            self.save_result(output_path, dataset, template_ids)
        finally:
            if self.log_store is not None:
                self.log_store.close()
            llm_call.set_failure_log(None)

        print('Parsing done. [Time taken: {!s}]'.format(datetime.now() - start_time))
        print(f"Final total query times = {self.total_query_times}")
        print(f"Final total tokens consumed = {self.total_tokens_consumed}")
        print(f"LLM calls: {llm_call.stats_summary()}")
        print(f"Cache matches given up: {dict(cache_tree.match_stats)}")

    def process_one_log(self, log: str, log_idx: int, total_line: int) -> int:
        """ Parse one line and return the index of its template in the cache's template list. """
        # A log with no letter or digit (e.g. "[") has no variable part to find: it is its own
        # template. It also tokenizes to nothing, so the cache could neither store nor match it
        # and every occurrence would query the LLM. Such logs bypass the LLM and the cache.
        if not any(ch.isalnum() for ch in log):
            return self.unmatched_template_id(log)

        result = self.cache_model.match(log)

        if result[0] == "NoMatch":
            log_examples = self.example_generate_model.get_examples(log, self.log_store)

            print("===========================================")
            print(f"Line-{log_idx}/{total_line}: No match. {log}")

            new_template = self.correction_model.check(log, self.llm_infer_model.parse_one_log(log, log_examples), len(log_examples))
            processed_new_template, template_idx = self.cache_model.add_template(log, new_template)
            # -1: the tree refused the template, because it is all "<*>" (the whole log is one
            # variable, e.g. "/dev/sda5") or has no tokens. Read back as template_list[-1], the
            # line would get whichever template was added last. All such lines with the same
            # template text share one template instead.
            if template_idx == -1:
                template_idx = self.unmatched_template_id(processed_new_template)

            print("queried_new_template: ", processed_new_template)
            print("===========================================")

            return int(template_idx)
        else:
            return int(result[1])

    def unmatched_template_id(self, template: str) -> int:
        """ The index of a template kept out of the tree, one per distinct template text. """
        if template not in self.unmatched_templates:
            self.unmatched_templates[template] = self.cache_model.cache_tree.add_unmatched_template(template)
        return self.unmatched_templates[template]

    def save_result(self, output_path, dataset, template_ids):
        """ Write the structured and template CSVs one line at a time.

        A line's template is looked up only now, because merges in the cache rewrite a
        template's text after lines were assigned to it. Templates are numbered by first
        appearance, as before.
        """
        output_file_path = os.path.join(output_path, f"{dataset}_full.log_structured.csv")
        output_template_path = os.path.join(output_path, f"{dataset}_full.log_templates.csv")
        template_list = self.cache_model.cache_tree.template_list
        event_ids = {}  # template text -> EventId number, in order of first appearance

        print("start writing log structured csv.")

        with open(output_file_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["LineId", "EventId", "Content", "EventTemplate"])
            for log_idx, (log, template_idx) in enumerate(zip(self.log_store, template_ids)):
                template = template_list[template_idx]
                event_id = event_ids.setdefault(template, len(event_ids) + 1)
                writer.writerow([log_idx + 1, event_id, log, template])

        print("end writing log structured csv.")

        with open(output_template_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["EventId", "EventTemplate"])
            for template, event_id in event_ids.items():
                writer.writerow([f"E{event_id}", template])
