import re

def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.DOTALL)
    if not blocks:  # handle an unclosed fence, or no fence at all
        m = re.search(r"```(?:python|py)?[ \t]*\n(.*)", text, re.DOTALL)
        return m.group(1) if m else text
    for b in blocks:          # prefer the first block that defines a function
        if "def " in b:
            return b
    return blocks[0]