import re
import textwrap
import time

from openai import OpenAI

from EFParser import config

from EFParser.utils.post_process import post_process_template

class OverSpecificCorrectionHelper:
    def __init__(self, model, api_key, base_url, is_functioning = True):
        super().__init__()

        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.response = ""
        self.is_functioning = is_functioning
        self.total_query_times = 0
        self.total_consumed_tokens = 0

        # Set the overall direction
        self.simple_background_prompt = ("You are a log parsing assistant.\n"
                                         )

        self.over_specific_requirement_prompt_template = (
            "# Basic Requirements:\n"
            "- I will give you a log.\n"
            "- Your task is to determine whether there are {info_type} in the log and replace the whole {info_type} in this log with {{variables}}.\n"
            "- {extra_tip}\n"
        )

        self.output_prompt = textwrap.dedent("""
                        Respond ONLY with the final result in this exact format:

                        Output Log: <your result here>

                        - Do not include explanations.
                        - Do not repeat the task.
                        - Do not include examples.
                        - Do not add any other words or punctuation.
                
                        [Example]
                        Input Log: Received file from user Alice at path /home/alice/file.txt
                        Output Log: Received file from user Alice at path <*>
                        
                        --- Example Above / Task Below ---

                        [Task]
                        Input Log: {}
                        Output Log:
                        """)

        self.path_requirement_prompt = self.over_specific_requirement_prompt_template.format(
            info_type="file path or url information",
            extra_tip="Most file paths and urls typically contain multiple slashes (/), which may serve as a useful signal when identifying them.")

        self.file_or_package_requirement_prompt = self.over_specific_requirement_prompt_template.format(
            info_type="file name or package name information",
            extra_tip="You can identify a file by checking for the presence of a file extension."
                      "And you can identify a package name by looking for dot-separated strings like com.example.app, where each segment consists of letters, digits, or underscores.")

        self.system_component_identifiers_requirement_prompt = self.over_specific_requirement_prompt_template.format(
            info_type="system component identifier",
            extra_tip="Pay special attention to short symbolic identifiers that may represent system entities."
        )

        self.assignment_check_prompt = (
            "# Basic Requirements:\n"
            "- I will give you a log.\n"
            "- Focus on the object after the = sign and determine whether it is a variable.\n"
            "- If it is a variable, replace the entire object with {variables}.\n"
            "- ⚠️ When encountering consecutive assignments (key1=val1 key2=val2 ...), you must replace **all objects after =** with {variables} to ensure structural consistency and coherence of the template."
            "# Positive Examples\n"
            "Input:  user=alice id=123 status=ok\n"
            "Output: user={variables} id={variables} status={variables}\n"
        )

    def get_over_specific_correction_prompt(self, log, base_prompt):
        llm_content = ""

        llm_content += base_prompt

        llm_content += self.output_prompt.format(log)

        messages = [{"role": "system", "content": self.simple_background_prompt},
                    {"role": "user",
                     "content": llm_content}]

        return messages

    def get_response_fallback(self, messages):
        retry_times = 0
        while retry_times < 3:
            try:
                if retry_times != 0:
                    print(f"over-specific correction module retry times = {retry_times}")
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

                self.response = extract_template_from_response([response.message.content for response in answers.choices][0])

                self.response, _ = post_process_template(self.response, [])

                usage = answers.usage
                self.total_query_times += 1
                self.total_consumed_tokens += usage.total_tokens

                print("Total over-specific query times = " + str(self.total_query_times))
                print("Total over-specific tokens consumed = " + str(self.total_consumed_tokens))

                return self.response

            except Exception as e:
                print("CorrectionModule Exception :", e)
                if "list index out of range" in str(e):
                    break
                retry_times += 1
        return ""

    def correct_over_specific_problem(self, log, log_template, base_prompt, susceptible_segments: list[str], original_susceptible: list[str]):

        messages = self.get_over_specific_correction_prompt(log, base_prompt)
        print("\t============ CorrectionModule Over-specific Prompt ====================")
        print(messages)

        time1 = time.time()
        _ = self.get_response_fallback(messages)
        query_time = time.time() - time1

        # print response
        print("\t============ CorrectionModule Over-specific Response ====================")
        print(self.response)

        print("\t============ CorrectionModule Over-specific Time Cost ====================")
        print(str(query_time))

        final_template = log_template

        log_tokens = message_split_simply(log)
        response_tokens = message_split_simply(self.response)

        # Replace tokens suspected to be variables if they are missing in LLM response
        for log_token in log_tokens:
            if log_token == "<*>":
                continue
            if log_token in original_susceptible and log_token not in response_tokens and susceptible_segments[original_susceptible.index(log_token)] not in response_tokens:
                print(f"curr template: {final_template}")
                print(f"token wait to be replaced: {susceptible_segments[original_susceptible.index(log_token)]}")
                pattern = rf"(?<![a-zA-Z0-9]){re.escape(susceptible_segments[original_susceptible.index(log_token)])}(?![a-zA-Z0-9])"
                final_template = re.sub(pattern, "<*>", final_template)

        # post process response
        final_template, post_process_result = post_process_template(final_template, [])

        if post_process_result:
            return final_template
        else:
            return log_template

    def check_over_specific(self, log, log_template):

        if not self.is_functioning:
            return log_template

        print("----------  start over-specific check  ----------")

        verify_path_existence, susceptible, original_susceptible = verify_over_specific_existence(log, log_template, is_path_like, False)

        if verify_path_existence:
            print(f"path susceptible: {susceptible}")
            log_template = self.correct_over_specific_problem(log, log_template, self.path_requirement_prompt,
                                                              susceptible, original_susceptible)
            log_template = re.sub(r'(?<!\S)/<\*>/(?!\S)', "<*>", log_template)

        verify_file_or_package_existence, susceptible, original_susceptible = verify_over_specific_existence(log, log_template, is_file_or_package_like, False)

        if verify_file_or_package_existence:
            print(f"file or package susceptible: {susceptible}")
            log_template = self.correct_over_specific_problem(log, log_template, self.file_or_package_requirement_prompt,
                                                              susceptible, original_susceptible)

        verify_system_component_identifier_existence, susceptible, original_susceptible = verify_over_specific_existence(log, log_template, is_system_component_identifier_like, False)

        if verify_system_component_identifier_existence:
            print(f"system component identifier susceptible: {susceptible}")
            log_template = self.correct_over_specific_problem(log, log_template, self.system_component_identifiers_requirement_prompt,
                                                              susceptible, original_susceptible)

        verify_need_assignment_check, susceptible, original_susceptible = verify_over_specific_existence(log, log_template, is_need_assignment_check, True)

        if verify_need_assignment_check:
            print(f"need assignment susceptible: {susceptible}")
            log_template = self.correct_over_specific_problem(log, log_template,
                                                              self.assignment_check_prompt,
                                                              susceptible, original_susceptible)
            if log_template.endswith("="):
                log_template += '<*>'

        log_template = [merge_short_meaningless_characters(token) for token in log_template.split()]
        log_template = " ".join(log_template)

        print("----------  finish over-specific check  ----------")
        print(f"template after check: {log_template}")
        return log_template

# Check whether there exist susceptible segments in the log template, identify susceptible segment in log template and restore it to original part(replace <*> with real part)
def verify_over_specific_existence(log, log_template, is_suspect, is_assignment_check):

    log_template_segments = message_split_simply(log_template)
    susceptible = []
    original_susceptible = []

    for log_template_segment in log_template_segments:
            if is_suspect(log_template, log_template_segment):
                original_susceptible_segment = find_original_part_according_to_template(log, log_template_segment)
                print(f"susceptible original segment: {original_susceptible_segment}")
                print(f"susceptible template segment: {log_template_segment}")
                susceptible.append(log_template_segment)
                original_susceptible.append(original_susceptible_segment)

    if not is_assignment_check:
        while '=' in susceptible:
            susceptible.remove('=')
        while '=' in original_susceptible:
            original_susceptible.remove('=')

    return len(susceptible) > 0, susceptible, original_susceptible

def is_path_like(log_template: str, segment: str) -> bool:
    return '/' in segment[1:-1]

def is_file_or_package_like(log_template: str, segment: str) -> bool:
    common_package_tld = ['com.', 'org.', 'net.', 'io.']
    if any(tld in common_package_tld for tld in log_template):
        if "<*>" in segment and 'exception' not in segment.lower():
            return True
        else:
            return False
    # Exclude consecutive ellipses (...) and function call cases like Init.()
    if '.' in segment[1:-1] and '..' not in segment and '()' not in segment and 'exception' not in segment.lower():
        if segment[-1] == '.':
            segment = segment[:-1]
        idx = segment.rfind('.')
        # Exclude situations like xxx.xxx.<*>, without extension we cannot determine whether it is a file name
        if idx + 1 < len(segment) and segment[idx + 1].isalpha():
            return True

    return False

# Check if the segment resembles a system component identifier
# (short alphanumeric token within paths, brackets, or following via/by).
def is_system_component_identifier_like(log_template: str, segment: str) -> bool:
    parts = message_split_simply(segment)
    log_template = re.escape(log_template)
    for part in parts:
        if len(part) <= 5 and re.search(r'[a-zA-Z]', part) and re.search(r'\d', part) and re.fullmatch(r'[a-zA-Z0-9]+', part):

            pattern1 = rf'(?:via|by|:|\[|\()\s*{part}'

            pattern2 = rf'{part}\s*(?:\]|\))'

            pattern3 = rf'[/.]{part}'

            pattern4 = rf'{part}/'

            if re.search(pattern1, log_template) or re.search(pattern2, log_template) or re.search(pattern3, log_template) or re.search(pattern4, log_template):

                return True

    return False

def is_need_assignment_check(log_template: str, segment: str) -> bool:
    if '=' not in segment:
        # Handle situations where there is space between '=' and content following
        if is_equal_before_substr(log_template, segment) and '<*>' not in segment:
            return True
        else:
            return False

    else:
        # Handle situations where '=' is directly followed by content with no space
        if segment.split('=', 1)[1]:
            if '<*>' not in segment.split('=', 1)[1]:
                return True
            else:
                return False
        else:
            if log_template.endswith(segment):
                return True
            else:
                return False

def is_equal_before_substr(s: str, substr: str) -> bool:
    idx = s.find(substr)
    if idx == -1:
        return False

    while idx != -1:

        j = idx - 1
        while j >= 0 and s[j].isspace():
            j -= 1

        idx = s.find(substr, idx + 1)

        if j >= 0 and s[j] == "=":
            return True

    return False

def extract_template_from_response(response_text: str) -> str:
    match = re.search(r'Output Log:(.*)', response_text, flags=re.IGNORECASE)
    if match:
        return match.groups()[0].strip()
    return response_text.strip()

def message_split_simply(message):
    punc = "!\"'()+,;=?[\]^`{|}~"

    splitters = "\s\\" + "\\".join(punc)
    splitter_regex = re.compile("([{}])".format(splitters))
    tokens = re.split(splitter_regex, message)

    tokens = list(filter(lambda x: x != "", tokens))

    tokens = [
        token.strip()
        for token in tokens
        if token != "" and token != ' '
    ]
    tokens = [
        token
        for idx, token in enumerate(tokens)
        if not (token == "<*>" and idx > 0 and tokens[idx - 1] == "<*>")
    ]
    return tokens

def find_original_part_according_to_template(log: str, template_part: str) -> str:
    escaped_pattern = re.escape(template_part)
    regex_pattern = escaped_pattern.replace(r'<\*>', '(.*)')
    log_parts= message_split_simply(log)
    for log_part in log_parts:
        match = re.search(regex_pattern, log_part)
        if match:
            return match.group(0)
    return ""

def merge_short_meaningless_characters(segment: str) -> str:
    tokens = re.findall(r'[A-Za-z0-9]', segment)
    if '<*>' in segment and 0 < len(tokens) <= 3 and ':' not in segment and '=' not in segment:
        return '<*>'
    return segment