import csv
import os
import time

import pandas as pd

from EFParser import config
from EFParser.utils.post_process import correct_single_template
from evaluation.evaluator_fta import compute_template_level_accuracy
from evaluation.evaluator_ga import compute_grouping_accuracy
from evaluation.evaluator_pa import calculate_parsing_accuracy


def prepare_results(output_dir):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # make a new summary file
    result_file = "summary.csv"
    if not os.path.exists(os.path.join(output_dir, config.model, result_file)):
        with open(os.path.join(output_dir, config.model, result_file), 'w') as csv_file:
            fw = csv.writer(csv_file, delimiter=',', quotechar='|', quoting=csv.QUOTE_MINIMAL)
            fw.writerow(['Dataset', 'identified_templates',
                         'ground_templates', 'GA', 'PA', 'FGA', 'PTA', 'RTA', 'FTA', 'query_times', 'consumed_tokens'])

    return result_file

def is_file_empty(file_path):
    with open(file_path, 'r') as file:
        content = file.read()
        return len(content) == 0

def evaluator(
        dataset,
        input_dir,
        output_dir,
        result_file,
        query_times,
        consumed_tokens
):
    print('\n=== Evaluation on %s ===' % dataset)

    ground_truth = os.path.join(input_dir, dataset, f"{dataset}_full.log_structured.csv")
    parsed_result = os.path.join(output_dir, config.model, dataset, f"{dataset}_full.log_structured.csv")

    print(f"Evaluate parsing result: {parsed_result}")
    if not os.path.exists(parsed_result) or is_file_empty(parsed_result):
        print("No output file generated.")
        result = dataset + ',' + \
                 "None" + ',' + \
                 "None" + ',' + \
                 "None" + ',' + \
                 "None" + ',' + \
                 "None" + ',' + \
                 "None" + ',' + \
                 "None" + ',' + \
                 "None" + ',' + \
                 "None" + '\n'

        with open(os.path.join(os.path.dirname(output_dir), result_file), 'a') as summary_file:
            summary_file.write(result)
        return

    parsed_result = pd.read_csv(parsed_result, dtype=str)
    parsed_result.fillna("", inplace=True)
    ground_truth = pd.read_csv(ground_truth, dtype=str)
    ground_truth['EventTemplate'] = ground_truth['EventTemplate'].apply(lambda x: correct_single_template(x))

    print("Start compute grouping accuracy")
    # calculate grouping accuracy
    start_time = time.time()
    GA, FGA = compute_grouping_accuracy(ground_truth, parsed_result)
    GA_end_time = time.time() - start_time
    print('Grouping Accuracy calculation done. [Time taken: {:.3f}]'.format(GA_end_time))

    # calculate parsing accuracyg
    start_time = time.time()
    PA = calculate_parsing_accuracy(ground_truth, parsed_result)
    PA_end_time = time.time() - start_time
    print('Parsing Accuracy calculation done. [Time taken: {:.3f}]'.format(PA_end_time))

    # calculate template-level accuracy
    start_time = time.time()
    tool_templates, ground_templates, FTA, PTA, RTA = compute_template_level_accuracy(dataset, ground_truth, parsed_result)
    TA_end_time = time.time() - start_time
    print('Template-level accuracy calculation done. [Time taken: {:.3f}]'.format(TA_end_time))

    result = dataset + ',' + \
             str(tool_templates) + ',' + \
             str(ground_templates) + ',' + \
             "{:.3f}".format(GA) + ',' + \
             "{:.3f}".format(PA) + ',' + \
             "{:.3f}".format(FGA) + ',' + \
             "{:.3f}".format(PTA) + ',' + \
             "{:.3f}".format(RTA) + ',' + \
             "{:.3f}".format(FTA) + ',' + \
             str(query_times) + ',' + \
             str(consumed_tokens) + '\n'

    with open(os.path.join(os.path.dirname(output_dir), "result", config.model, result_file), 'a') as summary_file:
        summary_file.write(result)
