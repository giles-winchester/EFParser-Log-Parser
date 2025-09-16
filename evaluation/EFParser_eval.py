import os
import sys

from EFParser import config
from EFParser.EFParser import EFParser
from evaluation.evaluator import evaluator, prepare_results
from evaluation.logger import Logger
from evaluation.settings import benchmark_settings

datasets = ["Apache", "BGL", "Hadoop" ,"HDFS", "HealthApp", "HPC", "Linux", "Mac", "OpenSSH", "OpenStack", "Proxifier", "Thunderbird", "Zookeeper", "Spark"]

small_datasets = ["Proxifier", "Apache", "HealthApp", "HPC", "Linux", "OpenSSH", "OpenStack", "Zookeeper", "Mac", "Hadoop"]

big_datasets = ["Spark", "HDFS", "Thunderbird", "BGL"]

if __name__ == "__main__":

    eval_datasets = []

    if sys.argv[1] == "all":
        eval_datasets = datasets
    elif sys.argv[1] == "small":
        eval_datasets = small_datasets
    elif sys.argv[1] == "big":
        eval_datasets = big_datasets
    else:
        eval_datasets.append(sys.argv[1])

    for dataset in eval_datasets:
        input_dir = "./dataset"
        output_dir = "./result"
        original_stdout = sys.stdout
        sys.stdout = Logger(os.path.join(output_dir, config.model, dataset, "log.txt"))

        model = EFParser(benchmark_settings[dataset]['log_format'])
        model.parse(dataset)

        result_file = prepare_results(output_dir)

        evaluator(dataset, input_dir, output_dir, result_file, model.total_query_times, model.total_tokens_consumed)

        sys.stdout = original_stdout


