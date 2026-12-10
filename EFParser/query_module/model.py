import re
import textwrap
import time

from openai import OpenAI

from EFParser import config

from EFParser.utils.post_process import post_process_template

class LLMQuery:
    def __init__(self, model_name, base_url, api_key):

        self.model = model_name
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url
        )

        self.total_query_times = 0
        self.total_consumed_tokens = 0

        self.system_prompt = (
            "You are a log parsing assistant supporting the cloud reliability team. "
            "Your task is to identify dynamic values in logs - "
            "the runtime values of variables in original logging statements.\n"
        )

        self.base_requirement_prompt = (
            "# Basic Requirements:\n"
            "- You will be given one primary log and several other similar logs from the same dataset.\n"
            "- Your task is to infer the generalized template that captures the common structure of these logs.\n"
            "- Replace all dynamic values in this log with {placeholder} and output the static log template.\n"
            "- Do not modify values already marked with ` <*> ` or `{placeholder}` — leave them as is.\n"
        )

        self.variables_example_prompt = (
            "# Guidelines on identifying variables:\n"
            "- Treat the following as dynamic variables: numbers, IP addresses, URLs, file paths, directory names, hexadecimal values, usernames or system names(e.g. user root -> user <*>), etc.\n"
            "- A full path (including filename), or a complex URL with domain/server address should be treated as a **single variable**, not split into parts.\n"
            "# Guidelines on non-variable content:\n"
            "- Do NOT mark static phrases that carry semantic meaning, such as error messages, exception types (e.g., `NullPointerException`), detailed commands, or partially logged messages.\n"
            "- Action words or status keywords (e.g., `started`, `succeeded`, `failed`, `loading`, `success`, `shutdown`, `startup`) are also considered static and should be kept in the template.\n"
        )

        self.output_prompt = textwrap.dedent("""
                Respond ONLY with the final result in this exact format:

                Output Template: <your result here>

                - Do not include explanations.
                - Do not repeat the task.
                - Do not include examples.
                - Do not add any other words or punctuation.
                
                [Example]
                Reference log 1: Received file from user Bob at path /home/bob/data.csv  
                Reference log 2: Received file from user Charlie at path /mnt/charlie/docs/report.pdf  
                Reference log 3: Received file from user David at path /data/david/archive.tar.gz
                Primary Log: Received file from user Alice at path /home/alice/file.txt
                Output Template: Received file from user <*> at path <*>

                --- Example Above / Task Below ---
                
                [Task]
                {}
                Primary Log: {}
                Output Template:
                """)

    def get_prompt(self, log_message: str, log_examples: list[str]) -> list[dict[str, str]]:

        examples = []
        ref_idx = 1
        for log_example in log_examples:
            examples.append(f"Reference log {ref_idx}: {log_example}")
            ref_idx += 1
        examples = "\n".join(examples)

        final_prompt = self.base_requirement_prompt + self.variables_example_prompt + self.output_prompt.format(examples, log_message)

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": final_prompt},
        ]

        print("\t============  Query  ====================")
        print(final_prompt)

        return messages

    def get_response(self, messages: list[dict[str, str]]) -> str:
        retry_times = 0
        while retry_times < 3:
            try:
                if retry_times != 0:
                    print(f"query module retry times = {retry_times}")
                answers = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=0,
                    # seed=1603,
                    # n=1,
                    # stop=None,
                    # request extras from config, e.g. reasoning off on Ollama
                    extra_body=config.extra_body,
                )

                if not [response.message.content for response in answers.choices][0]:
                    retry_times += 1
                    continue

                response = [response.message.content for response in answers.choices][0]

                usage = answers.usage
                self.total_query_times += 1
                self.total_consumed_tokens += usage.total_tokens

                print("Total basic query times = " + str(self.total_query_times))
                print("Total basic tokens consumed = " + str(self.total_consumed_tokens))

                return response


            except Exception as e:
                print("query module Exception :", e)
                if "list index out of range" in str(e):
                    break
                retry_times += 1

        return ""

    def parse_one_log(self, log_message:str, log_examples: list[str]) -> str:
        messages = self.get_prompt(log_message, log_examples)

        time1 = time.time()
        response = extract_template_from_response(self.get_response(messages))
        query_time = time.time() - time1

        print("\t============  Response  ====================")
        print(response)
        print("\t============  Query time  ====================")
        print(query_time)

        processed_template, post_processed_result = post_process_template(response, [])

        if not post_processed_result:
            return log_message

        return processed_template

def extract_template_from_response(response_text: str) -> str:
    match = re.search(r'Output Template:(.*)', response_text, flags=re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return response_text.strip()

