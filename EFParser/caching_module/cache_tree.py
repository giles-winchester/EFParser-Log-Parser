import re
import sys
from collections import Counter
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


# A match explores at most this many (tree node, token position) states, well under a second;
# past it the log is treated as not matching (it goes to the LLM) and counted in match_stats.
# 20 <*> against a 2,002-token log takes ~170k states (~70 ms).
MAX_MATCH_STATES = 1_000_000
match_stats = Counter()


class _TooManyStates(Exception):
    pass


def match_template(match_tree, log_tokens):
    """ The best template in the tree matching the log's tokens: (template, id, parameters).

    A token matches its own node; a <*> matches any run of tokens, including none. Best means
    most non-<*> tokens, then fewest <*>; among equals, the first found in this search order:
    the token's own child, then <*> ending before each later token that continues the <*> node
    (in position order), then <*> running to the end.

    The best match from a (node, position) state does not depend on how the search got there,
    so each state is solved once, and the best over "<*> ends at j, for any j >= i" is built
    from the one for j >= i + 1. Searching every path instead, as this did before, costs about
    C(n, k) for k <*> between repeated tokens in an n-token log: 169 s for 6 <*> and 82 tokens.
    """
    n = len(log_tokens)
    states = 0
    best_memo = {}    # (node, i) -> best match from node at position i
    suffix_memo = {}  # (<*> node, i) -> best match from it at the first j >= i it can continue at

    # A match is (sort key, template entry, params); params is a chain (span, rest) of the
    # (start, end) token spans each <*> covers, turned into strings only for the result.
    def better(a, b):
        return b if a is None or (b is not None and b[0] < a[0]) else a

    def entry_at(tree, params):
        entry = tree.get(LEAF)
        return None if entry is None else ((-entry[0], entry[1]), entry, params)

    def count_state():
        nonlocal states
        states += 1
        if states > MAX_MATCH_STATES:
            raise _TooManyStates

    def best(node, i):
        key = (id(node), i)
        if key in best_memo:
            return best_memo[key]
        count_state()
        if i == n:
            found = entry_at(node, None)
            if "<*>" in node:
                found = better(found, entry_at(node["<*>"], ((n, n), None)))
        else:
            found = None
            child = node.get(log_tokens[i])
            if child is not None:
                found = best(child, i + 1)
            wild = node.get("<*>")
            if wild is not None:
                cont = suffix(wild, i)
                if cont is not None:
                    j, match = cont
                    found = better(found, (match[0], match[1], ((i, j), match[2])))
                end = best(wild, n)
                if end is not None:
                    found = better(found, (end[0], end[1], ((i, n), end[2])))
        best_memo[key] = found
        return found

    def suffix(wild, i):
        """ (j, best(wild, j)) for the first j >= i with the best match, j a token wild continues at. """
        w = id(wild)
        pending, j = [], i
        while j < n and (w, j) not in suffix_memo:
            pending.append(j)
            j += 1
        found = suffix_memo.get((w, j))
        for j in reversed(pending):  # filled from the end, so recursion stays shallow
            count_state()
            here = best(wild, j) if log_tokens[j] in wild else None
            if here is not None and (found is None or here[0] <= found[1][0]):
                found = (j, here)  # <=: on a tie the earlier j wins
            suffix_memo[(w, j)] = found
        return found

    try:
        found = best(match_tree, 0)
    except _TooManyStates:
        match_stats["over MAX_MATCH_STATES, treated as no match"] += 1
        return False, False, []
    if found is None:
        return False, False, []
    params, chain = [], found[2]
    while chain is not None:
        (a, b), chain = chain
        params.append("".join(log_tokens[a:b]))
    return found[1][2], found[1][3], tuple(params)


def get_all_templates(move_tree):
    result = []
    for key, value in move_tree.items():
        if isinstance(value, tuple):
            result.append(value[2])
        else:
            result = result + get_all_templates(value)
    return result
