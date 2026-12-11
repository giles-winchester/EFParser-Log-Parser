import re
import sys
from typing import Tuple

sys.setrecursionlimit(1000000)

"""
The implementation of CacheTree is based on LILAC.
"""

# Key of a node's template entry. Tokens are non-empty strings, so it can never be mistaken for a
# child token: keying the entry by its joined tokens let a template "Done" and a log "Done Done"
# collide, and matching stepped into the entry as if it were a subtree.
LEAF = None

def print_tree(move_tree, indent=' '):
    for key, value in move_tree.items():
        if isinstance(value, dict):
            print(f'{indent}|- {key}')
            print_tree(value, indent + '|  ')
        elif isinstance(value, tuple):
            print(f'{indent}|- {key}: tuple')
        else:
            print(f'{indent}|- {key}: {value}')


class CacheTree(object):
    def __init__(self):
        self.template_tree = {}
        self.template_list = []

    def add_templates(self, event_template, idx = None):

        template_tokens = message_split(event_template)

        if idx is None:
            if not template_tokens or event_template == "<*>":
                return -1

            log_id = self.insert(event_template, template_tokens, len(self.template_list))
            self.template_list.append(event_template)
            return log_id
        else:
            self.insert(event_template, template_tokens, idx)
            self.template_list[idx] = event_template
            return idx

    def add_unmatched_template(self, event_template):
        """ Give a template an index without adding it to the tree, so no log can match it.

        For logs the tree cannot hold, e.g. punctuation only, which tokenize to nothing.
        """
        self.template_list.append(event_template)
        return len(self.template_list) - 1

    def insert(self, event_template, template_tokens, template_id):
        start_token = template_tokens[0]
        if start_token not in self.template_tree:
            self.template_tree[start_token] = {}
        move_tree = self.template_tree[start_token]

        index = 1
        while index < len(template_tokens):
            token = template_tokens[index]
            if token not in move_tree:
                move_tree[token] = {}
            move_tree = move_tree[token]
            index += 1

        move_tree[LEAF] = (
            sum(1 for s in template_tokens if s != "<*>"),
            template_tokens.count("<*>"),
            event_template,
            template_id
        )  # statistic length, count of <*>, original_log, template_id
        return template_id

    def delete(self, event_template):
        try:
            template_tokens = message_split(event_template)
            start_token = template_tokens[0]
            if start_token not in self.template_tree:
                return False, []
            move_tree = self.template_tree[start_token]

            index = 1
            while index < len(template_tokens):
                token = template_tokens[index]
                if token not in move_tree:
                    return False, []
                move_tree = move_tree[token]
                index += 1
            if LEAF not in move_tree:
                return False, []
            old_id = move_tree[LEAF][3]
            del move_tree[LEAF]
            return True, old_id
        except Exception as e:
            print(f"Cache tree delete exception: {e}")
            return False, []

    def match_event(self, log) -> Tuple[str, str, list]:
        return tree_match(self.template_tree, log)

def post_process_tokens(tokens, punc):
    excluded_str = ['=', '|', '(', ')']
    for i in range(len(tokens)):
        if tokens[i].find("<*>") != -1:
            tokens[i] = "<*>"
        else:
            new_str = ""
            for s in tokens[i]:
                if (s not in punc and s != ' ') or s in excluded_str:
                    new_str += s
            tokens[i] = new_str
    return tokens


# splitter_regex = re.compile("(<\*>|[^A-Za-z])")
def message_split(message):
    # print(string.punctuation)
    punc = "!\"#$%&'()+,-/:;=?@.[\]^_`{|}~"
    # print(punc)
    # punc = re.sub("[*<>\.\-\/\\]", "", string.punctuation)
    splitters = "\s\\" + "\\".join(punc)
    # print(splitters)
    # splitters = "\\".join(punc)
    # splitter_regex = re.compile("([{}]+)".format(splitters))
    splitter_regex = re.compile("([{}])".format(splitters))
    tokens = re.split(splitter_regex, message)

    tokens = list(filter(lambda x: x != "", tokens))

    # print("tokens: ", tokens)
    tokens = post_process_tokens(tokens, punc)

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
    # print("tokens: ", tokens)
    # tokens = [token.strip() for token in message.split()]
    # print(tokens)
    return tokens


def tree_match(match_tree, log_content) -> Tuple[str, str, list]:
    log_tokens = message_split(log_content)
    # print("log tokens: ", log_tokens)
    template, template_id, parameter_str = match_template(match_tree, log_tokens)
    if template:
        return template, template_id, parameter_str
    else:
        return "NoMatch", "NoMatch", parameter_str


def match_template(match_tree, log_tokens):
    results = []
    find_template(match_tree, log_tokens, results, [], 1)
    if len(results) > 1:
        new_results = []
        for result in results:
            if result[1] is not None and result[2] is not None:  # result[0] is LEAF for every match
                new_results.append(result)
    else:
        new_results = results
    if len(new_results) > 0:
        if len(new_results) > 1:
            new_results.sort(key=lambda x: (-x[1][0], x[1][1]))
        return new_results[0][1][2], new_results[0][1][3], new_results[0][2]
    return False, False, []


def get_all_templates(move_tree):
    result = []
    for key, value in move_tree.items():
        if isinstance(value, tuple):
            result.append(value[2])
        else:
            result = result + get_all_templates(value)
    return result


def find_template(move_tree, log_tokens, result, parameter_list, depth):
    flag = 0  # no futher find
    if len(log_tokens) == 0:
        for key, value in move_tree.items():
            if isinstance(value, tuple):
                result.append((key, value, tuple(parameter_list)))
                flag = 2  # match
        if "<*>" in move_tree:
            parameter_list.append("")
            move_tree = move_tree["<*>"]
            if isinstance(move_tree, tuple):
                result.append(("<*>", None, None))
                flag = 2  # match
            else:
                for key, value in move_tree.items():
                    if isinstance(value, tuple):
                        result.append((key, value, tuple(parameter_list)))
                        flag = 2  # match
    else:
        token = log_tokens[0]

        if token in move_tree:
            find_result = find_template(move_tree[token], log_tokens[1:], result, parameter_list, depth + 1)
            if find_result:
                flag = 2  # match
            elif flag != 2:
                flag = 1  # futher find but no match
        if "<*>" in move_tree:
            if isinstance(move_tree["<*>"], dict):
                next_keys = move_tree["<*>"].keys()
                next_continue_keys = []
                for nk in next_keys:
                    nv = move_tree["<*>"][nk]
                    if not isinstance(nv, tuple):
                        next_continue_keys.append(nk)
                idx = 0
                # print("len : ", len(log_tokens))
                while idx < len(log_tokens):
                    token = log_tokens[idx]
                    # print("try", token)
                    if token in next_continue_keys:
                        # print("add", "".join(log_tokens[0:idx]))
                        parameter_list.append("".join(log_tokens[0:idx]))
                        # print("End at", idx, parameter_list)
                        find_result = find_template(
                            move_tree["<*>"], log_tokens[idx:], result, parameter_list, depth + 1
                        )
                        if find_result:
                            flag = 2  # match
                        elif flag != 2:
                            flag = 1  # futher find but no match
                            # relevant_templates = relevant_templates + find_result[1]
                        if parameter_list:
                            parameter_list.pop()
                    idx += 1
                if idx == len(log_tokens):
                    parameter_list.append("".join(log_tokens[0:idx]))
                    find_result = find_template(
                        move_tree["<*>"], log_tokens[idx + 1:], result, parameter_list, depth + 1
                    )
                    if find_result:
                        flag = 2  # match
                    else:
                        if flag != 2:
                            flag = 1
                    if parameter_list:
                        parameter_list.pop()
    if flag == 2:
        return True
    else:
        return False