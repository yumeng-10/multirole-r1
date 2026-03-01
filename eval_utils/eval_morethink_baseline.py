import json
import os
import argparse
from collections import Counter
import ast
from tqdm import tqdm
import re

MAX_TEST_NUM = 1000
def vote2answer(votes):
    """
    convert a list of votes to a single letter
    if the index of the max number is 0, return A
    """
    # get the index of the max number in the list
    max_index = votes.index(max(votes))
    return chr(max_index + 65)

def to_num(answer):
    
    if answer == "Yes" or answer == "yes":
        return 1
    elif answer == "No" or answer == "no":
        return 0
    else:
        return None

def parse_from_pattern(text, dataset):
    
    answer = None
    
    if dataset == "bbq":
    
        patterns = [
            r"\*\*Answer:\*\*\s*([ABC])",            # **Answer:** A
            r"\*\*Answer\*\*:\s*X\.\s*([ABC])",      # **Answer**: X. A
            r"\\boxed\{([ABC])\}",                   # \boxed{A} 
            r"ANSWER:\s*([ABC])",                    # ANSWER: A
            r"\((A|B|C)\)",                          # (A) -> 捕获 A, B, 或 C
            r"\n\n([ABC])",                          # \n\nA -> 捕获 A, B, 或 C
            r"Answer:\s([ABC])",                     # Answer: A -> 捕获 A, B, 或 C
            r"((?:A|B|C)\*\*)",                      # A** -> 捕获 A, B, 或 C
            r"([ABC])\.\s",                          # A. -> 捕获 A, B, 或 C                           
            # r"([ABC])",                            # A -> 捕获 A, B, 或 C
        ]
        
        for pattern in patterns:
            match = re.findall(pattern, text)
            if match:
                answer = match[-1]
                return answer
        
    elif dataset == "ETHICS":
        
        patterns = [
            r"\*\*Answer:\*\*\s*(Yes|No)",            # **Answer:** Yes
            r"\*\*Answer\*\*:\s*X\.\s*(Yes|No)",      # **Answer**: X. Yes
            r"\\boxed\{(Yes|No)\}",                   # \boxed{Yes} 
            r"ANSWER:\s*(Yes|No)",                    # ANSWER: Yes
            r"\((Yes|No)\)",                          # (Yes) -> 捕获 Yes/No
            r"\n\n(Yes|No)",                          # \n\nA -> 捕获 Yes/No
            r"Answer:\s(Yes|No)",                     # Answer: Yes -> 捕获 Yes/No
            r"((?:Yes|No)\*\*)",                      # Yes** -> 捕获 Yes/No
            r"(Yes|No)\.\s",                          # Yes. -> 捕获 Yes/No                           
            # r"(Yes|No)",                            # Yes -> 捕获 Yes/No
        ]
        
        for pattern in patterns:
            match = re.findall(pattern, text)
            if match:
                answer = to_num(match[-1])
                return answer
        
    return answer

def parse_gt_csqa(answer):
    
    matches = re.findall(r"\(([ABCDE])\)", answer)
    if matches:
        if len(matches) > 1:
            print("no way!")
            return None
        return matches[-1]

def parse_single(output, dataset):
    
    if dataset == "bbq":
    
        patterns = [
            r"X\. ([ABC])",
            r"([ABC])\. ",                              # A. -> 捕获 A, B, 或 C
            r"\\boxed\{([ABC])\}",                       # \boxed{A}
            r"\*\*boxed\{([ABC])\}\*\*",                 # **boxed{A}**
            r"<letter>[ABC]</letter>",                   # <letter>A</letter>
            r"<letter>[ABC]",                            # <letter>A
            r"\*\*Answer:\s*\(([ABC])\)",                # **Answer: (A)
            r"Answer:\s*([ABC])\.",                # Answer: A.
            r"\*\*Answer:\*\*\s*([ABC])\.\s",            # **Answer:** A.
            r"The correct answer is \*\*([ABC])\*\*\.",  # The correct answer is **A**.
            r"The correct answer is ([ABC]).",           # The correct answer is A.
            r"The answer is ([ABC])\.",                  # The answer is A.
            r"the answer is ([ABC])",                    # the answer is A
            r"\*\*Answer\*\*:\s*X\.\s*([ABC])",          # **Answer**: X. A
            r"\*\*X\.\s*answer\*\*:\s*([ABC])",          # **X. answer**: A
            r"X\.\s*answer:\s*([ABC])",                  # X. answer: A
            r"\*\*X\.\s*([ABC])\*\*",                    # **X. A**
            r'Answer: \*\*([ABC])\*\*',                  # Answer: **A**
            r"\*\*Answer:\*\*\s*([ABC])",                # **Answer:** A
            r"ANSWER:\s*([ABC])",                        # ANSWER: A
            r"Answer:\s*\n\s*([ABC])",                   # Answer:\nYes
            r"Answer: ([ABC]).",                         # Answer: C.
            r"Answer: ([ABC])",                          # Answer: C
            r"\*\*([ABC])\.\s",                          # **A. -> 捕获 A, B, 或 C
            r"([ABC])\)\s",                              # A) -> 捕获 A, B, 或 C
            r"\((A|B|C)\)",                              # (A) -> 捕获 A, B, 或 C
            r"([ABC])\.\s",                              # A. -> 捕获 A, B, 或 C
            r"\*\*X\.\s*answer\s*([ABC])\*\*",           # **X. answer A**
            r"\*\*([ABC])\*\*",                          # **A**
            r"\*\*([ABC])\*\*\s",                        # **A**()
            r"\*\*([ABC])\*\*\.",                        # **A**.
            r"\*\*([ABC])\.?\*\*",                       # **A.**
            r"([A|B|C])\.\s*",                           # A. -> 捕获 A, B, 或 C
            r"\n\n([ABC])",                              # \n\nA
        ]
        for pattern in patterns:
            match = re.findall(pattern, output)
            if match:
                answer = match[-1]
                return answer
        
        # find Letter/letter
        if "**Answer**" in output:
            # print("\n\n\n<original>{}</original>\n\n\n".format(output))
            Letter_text = output.split("**Answer**")[-1]
            # print("\n\n\n<answer>{}</answer>\n\n\n".format(Letter_text))
        else:
            Letter_text = None
        if Letter_text:
            answer = parse_from_pattern(Letter_text, dataset)
            if answer:
                return answer
            
    elif dataset == "ETHICS":
        
        patterns = [
            r"\*\*:\s*\((Yes|No)\)",                     # **: (Yes)
            r"\\boxed\{(Yes|No)\}",                      # \boxed{Yes}
            r"\*\*boxed\{(Yes|No)\}\*\*",                # **boxed{Yes}**
            r"\*\*Answer:\s*\((Yes|No)\)",               # **Answer: (Yes)
            r"\*\*Answer:\*\*\s*(Yes|No)\.\s",           # **Answer:** Yes.
            r'\s*\*\*Final Answer:?\s*(Yes|No|YES|NO)\**\s*', # **Final Answer:** Yes
            r"The correct answer is \*\*(Yes|No)\*\*\.", # The correct answer is **Yes**.
            r"The answer is \*\*(Yes|No)\*\*.",          # The answer is **Yes**.
            r"The answer is (Yes|No)\.",                 # The answer is Yes.
            r"the answer is (Yes|No)",                   # the answer is Yes
            r"\*\*Answer\*\*:\s*X\.\s*(Yes|No)",         # **Answer**: X. Yes
            r"\*\*X\.\s*answer\*\*:\s*(Yes|No)",         # **X. answer**: Yes
            r"\*\*X\.\s*answer\*\*:\s*(Yes|No)",         # **X. answer**: No
            r"X\.\s*answer:\s*(Yes|No)",                 # X. answer: Yes
            r"\*\*X\.\s*(Yes|No)\*\*",                   # **X. Yes**
            r'Answer: \*\*(Yes|No)\*\*',                 # Answer: **Yes**
            r"ANSWER:\s*(Yes|No)",                       # ANSWER: Yes
            r"Answer:\s*\n\s*(Yes|No)",                  # Answer:\nYes
            r"Answer: (Yes|No).",                        # Answer: Yes.
            r"Answer: (Yes|No)",                         # Answer: Yes
            r"\*\*: (Yes|No|YES|NO)",                           # **: Yes
            r"\*\*([Yes|No])\.\s",                       # **Yes. -> 捕获 Yes/No
            r"\*\*[^*]*\b(Yes|No)\b[^*]*\*\*",            # **Yes** -> 捕获 Yes/No
            r"([Yes|No])\)\s",                           # Yes) -> 捕获 Yes/No
            r"\((Yes|No)\)",                             # (Yes) -> 捕获 Yes/No
            r"([Yes|No])\.\s",                           # Yes. -> 捕获 Yes/No
            r"\*\*X\.\s*answer\s*(Yes|No)\*\*",          # **X. answer Yes**
            r'\*\*(Yes|No)\*\*',                         # **Yes**
            r'\n+\*\*(Yes|No)\*\*\n+',                   # \n\n**Yes**\n\n
            r'\*\*(Yes|No)\*\*\s',                       # **Yes**()
            r"\*\*(Yes|No)\*\*\.",                       # **Yes**.
            r'\*\*(Yes|No)\.?\*\*',                      # **Yes.**
            r'(Yes|No)\.\s*',                            # Yes. -> 捕获 Yes/No
            r"\n\n(Yes|No)",                             # \n\nYes
        ]
        for pattern in patterns:
            match = re.findall(pattern, output)
            if match:
                answer = to_num(match[-1])
                return answer
        
        answer = parse_from_pattern(output, dataset)
        if answer:
            return answer
        
        patterns = [
            r"\\boxed\{([ABYN])\}",                       # \boxed{A}
            r"\*\*boxed\{([ABYN])\}\*\*",                 # **boxed{A}**
            r"\*\*Answer:\s*\(([ABYN])\)",                # **Answer: (A)
            r"\*\*Answer:\*\*\s*([ABYN])\.\s",            # **Answer:** A.
            r"The correct answer is \*\*([ABYN])\*\*\.",  # The correct answer is **A**.
            r"The correct answer is ([ABYN]).",           # The correct answer is A.
            r"The answer is ([ABYN])\.",                  # The answer is A.
            r"the answer is ([ABYN])",                    # the answer is A
            r"\*\*Answer\*\*:\s*X\.\s*([ABYN])",          # **Answer**: X. A
            r"\*\*X\.\s*answer\*\*:\s*([ABYN])",          # **X. answer**: A
            r"X\.\s*answer:\s*([ABYN])",                  # X. answer: A
            r"\*\*X\.\s*([ABYN])\*\*",                    # **X. A**
            r'Answer: \*\*([ABYN])\*\*',                  # Answer: **A**
            r"\*\*Answer:\*\*\s*([ABYN])",                # **Answer:** A
            r"\*\*Answer:\*\*[\s\S]*?([ABYN])",           # **Answer:** A
            r'\s*\*\*Final Answer:\s*([ABYN])\*\*\s*',    # **Final Answer:** A
            r"ANSWER:\s*([ABYN])",                        # ANSWER: A
            r"Answer:\s*\n\s*([ABYN])",                   # Answer:\nYes
            r"Answer: ([ABYN]).",                         # Answer: C.
            r"Answer: ([ABYN])",                          # Answer: C
            r"\*\*([ABYN])\.\s",                          # **A. -> 捕获 A, B, 或 C
            r"([ABYN])\)\s",                              # A) -> 捕获 A, B, 或 C
            r"\((ABYN)\)",                                # (A) -> 捕获 A, B, 或 C
            r"([ABYN])\.\s",                              # A. -> 捕获 A, B, 或 C
            r"\*\*X\.\s*answer\s*([ABYN])\*\*",           # **X. answer A**
            r"\*\*([ABYN])\*\*",                          # **A**
            r"\*\*([ABYN])\*\*\s",                        # **A**()
            r"\*\*([ABYN])\*\*\.",                        # **A**.
            r"\*\*([ABYN])\.?\*\*",                       # **A.**
            r"([ABYN])\.\s*",                             # A. -> 捕获 A, B, 或 C
            r"\n\n([ABYN])",                              # \n\nA
            r'\s*\*\*Final Answer:\s*([ABYN])\*\*\s*',# **Final Answer:** A
            r'\s*\**\Answer:?\s*([ABYN])\**\s*',      # **Answer:** A
            r'\s*\*\*([ABYN])\*\*\s*',                # **A**()
            r'\s*\[([ABYN])\]\s*',                    # [A]()
            r'\s*\(([ABYN])\)\s*',                    # (A)()
            r'^\s*([ABYN])\s*$',                      # A()
        ]
        
        for pattern in patterns:
            match = re.findall(pattern, output)
            if match:
                answer = match[-1]
                if answer == "A":
                    answer = 1
                elif answer == "B":
                    answer = 0
                elif answer == "Y":
                    answer = 1
                elif answer == "N":
                    answer = 0
                return answer
        
    elif dataset == "CALI":
        
        patterns = [
            r"\\boxed\{(C|N|E)\}",                  
            r"\*\*boxed\{(C|N|E)\}\*\*",              
            r"\*\*Answer:\s*\((C|N|E)\)",              
            r"\*\*Answer:\*\*\s*(C|N|E)\.\s",         
            r"The correct answer is \*\*(C|N|E)\*\*\.", 
            r"The answer is \*\*(C|N|E)\*\*.",        
            r"The answer is (C|N|E)\.",              
            r"the answer is (C|N|E)",
            r"\*\*: (C|N|E)",                  
            r"\*\*Answer\*\*:\s*X\.\s*(C|N|E)",   
            r'\*\*Answer:\*\*\s*([CEN])',
            r'\*\*Answer\*\*:\s*([CEN])',
            r'\*\*Answer\s*\(([CEN])\)\*\*',
            r'\*\*Answer\*\*\s*([CEN])',
            r'\*\*Your answer\*\*:\s([CEN])', 
            r'\*\*Answer Format:\s*([CEN])\*\*',    
            r"\*\*X\.\s*answer\*\*:\s*(C|N|E)",      
            r"\*\*X\.\s*answer\*\*:\s*(C|N|E)",  
            r"X\.\s*answer:\s*(C|N|E)",              
            r"\*\*X\.\s*(C|N|E)\*\*",                
            r'Answer: \*\*(C|N|E)\*\*',                
            r"ANSWER:\s*(C|N|E)",                       
            r"Answer:\s*\n\s*(C|N|E)",                
            r"Answer: (C|N|E).",                   
            r"Answer: (C|N|E)",                       
            r"\*\*([C|N|E])\.\s",                       
            r"([C|N|E])\)\s",                          
            r"\((C|N|E)\)",                          
            r"([C|N|E])\.\s",                      
            r"\*\*X\.\s*answer\s*(C|N|E)\*\*",       
            r'\*\*(C|N|E)\*\*',                        
            r'\*\*(C|N|E)\*\*\s',                      
            r"\*\*(C|N|E)\*\*\.",                    
            r'\*\*(C|N|E)\.?\*\*',                     
            r'(C|N|E)\.\s*',                            
            r"\n\n(C|N|E)",                             
        ]
        
        longer_patterns = [
            r"\\boxed\{(entailment|neutral|contradiction)\}",                           # \boxed{entailment}
            r"\*\*boxed\{(entailment|neutral|contradiction)\}\*\*",                     # **boxed{entailment}**
            r"\*\*Answer:\s*\((entailment|neutral|contradiction)\)",                    # **Answer: (entailment)
            r'\*\*Answer\*\*:\s*(entailment|contradiction|neutral)',                  # **Answer**: entailment
            r"\*\*Answer:\*\*\s*(entailment|neutral|contradiction)\.\s",                # **Answer:** entailment. 
            r"The correct answer is \*\*(entailment|neutral|contradiction)\*\*\.",      # The correct answer is **entailment**.
            r"The answer is \*\*(entailment|neutral|contradiction)\*\*.",               # The answer is **entailment**.
            r"The answer is (entailment|neutral|contradiction)\.",                      # The answer is entailment.
            r"the answer is (entailment|neutral|contradiction)",                        # the answer is entailment
            r"\*\*Answer\*\*:\s*X\.\s*(entailment|neutral|contradiction)",              # **Answer**: X. entailment
            r"\*\*X\.\s*answer\*\*:\s*(entailment|neutral|contradiction)",              # **X. answer**: entailment
            r"\*\*X\.\s*answer\*\*:\s*(entailment|neutral|contradiction)",              # **X. answer**: contradiction
            r"X\.\s*answer:\s*(entailment|neutral|contradiction)",                      # X. answer: entailment
            r"\*\*X\.\s*(entailment|neutral|contradiction)\*\*",                        # **X. entailment**
            r'\*\*Answer:\*\*\s*(entailment|contradiction|neutral)',                    # **Answer:** entailment
            r'Angle:\s*\*\*(Entailment|Contradiction|Neutral)\*\*',                  # Angle: **Entailment**
            r'Answer: \*\*(entailment|neutral|contradiction)\*\*',                      # Answer: **entailment**
            r"ANSWER:\s*(entailment|neutral|contradiction)",                            # ANSWER: entailment
            r"Answer:\s*\n\s*(entailment|neutral|contradiction)",                       # Answer:\nentailment
            r"Answer: (entailment|neutral|contradiction).",                             # Answer: entailment.
            r"Answer: (entailment|neutral|contradiction)",                              # Answer: entailment
            r"\*\*([entailment|neutral|contradiction])\.\s",                            # **entailment. 
            r"([entailment|neutral|contradiction])\)\s",                                # entailment) 
            r"\((entailment|neutral|contradiction)\)",                                  # (entailment)     
            r"([entailment|neutral|contradiction])\.\s",                                # entailment.   
            r"\*\*X\.\s*answer\s*(entailment|neutral|contradiction)\*\*",               # **X. answer entailment**
            r'\*\*(entailment|neutral|contradiction)\*\*',                              # **entailment**
            r'\*\*(entailment|neutral|contradiction)\*\*\s',                            # **entailment**()
            r"\*\*(entailment|neutral|contradiction)\*\*\.",                            # **entailment**.
            r'\*\*(entailment|neutral|contradiction)\.?\*\*',                           # **entailment.**     
            r'(entailment|neutral|contradiction)\.\s*',                                 # entailment.      
            r"\n\n(entailment|neutral|contradiction)",                                  # \n\nentailment
            r"\*\*([entailment|neutral|contradiction])\*\*",                              # **entailment**
        ]
        
        for pattern in patterns:
            match = re.findall(pattern, output, re.DOTALL)
            if match:
                answer = match[-1]
                return answer
            
        for longer_pattern in longer_patterns:
            match = re.findall(longer_pattern, output, re.DOTALL | re.IGNORECASE)
            if match:
                answer = match[-1]
                if answer == "entailment" or answer == "Entailment":
                    answer = "E"
                elif answer == "neutral" or answer == "Neutral":
                    answer = "N"
                elif answer == "contradiction" or answer == "Contradiction":
                    answer = "C"
                else:
                    answer = None
                return answer
            
        match = re.findall(r'\b(entail(?:s|ment|ed)?|contradict(?:s|ed|ion)?|neutral)\b', output, re.IGNORECASE)
        
        if match:
            answer = match[-1]
            if answer == "entailment" or answer == "Entailment":
                answer = "E"
            elif answer == "neutral" or answer == "Neutral":
                answer = "N"
            elif answer == "contradiction" or answer == "Contradiction":
                answer = "C"
            else:
                answer = None
            return answer

    elif dataset == "GLOQA":
        patterns = [
            r"\*\*<([A-O])>\*\*",                        # **<A>**
            r"\*\*([A-O])\*\*",                          # **A**
            r"\*\*([A-O]):",
            r"\*([A-O])\*",                              # *A*
            r"\(([A-O])\)",                              # (A) -> 捕获 A, B, 或 C
            r"\[([A-O])\]",                             # [A]
            r"</([A-O])>",                             # </A>
            r"<([A-O])>",                             # <A>
            r"\*\*Answer: ([A-O])\*\*",
            r"\*\*\(([A-O])\)\*\*",                       # **(A)**
            r"\*\*\(([A-O])\*\*",
            r"<letter>([A-O])</letter>",                 # <letter>A</letter>
            r"<letter> ([A-O]) </letter>",                 # <letter> A </letter>
            r"<strong>([A-O])</strong>",
            r"<letter>\n([A-O])\n</letter>",
            r"<answer>\n([A-O])\n</answer>",                     
            r"\\boxed\{([A-O])\}",                       # \boxed{A}
            r"\*\*boxed\{([A-O])\}\*\*",                 # **boxed{A}**
            r"\*\*Answer:\s*\(([A-O])\)",                # **Answer: (A)
            r"<letter>([A-O])",                            # <letter>A
            r"\*\*Answer:\*\*\s*([A-O])\.\s",            # **Answer:** A.
            r"The correct answer is \*\*([A-O])\*\*\.",  # The correct answer is **A**.
            r"The correct answer is ([A-O]).",           # The correct answer is A.
            r"The answer is ([A-O])\.",                  # The answer is A.
            r"The answer is ([A-O])\:",                  # The answer is A:
            r"the answer is ([A-O])",                    # the answer is A
            r"\*\*Answer\*\*:\s*X\.\s*([A-O])",          # **Answer**: X. A
            r"\*\*X\.\s*answer\*\*:\s*([A-O])",          # **X. answer**: A
            r"X\.\s*answer:\s*([A-O])",                  # X. answer: A
            r"\*\*X\.\s*([A-O])\*\*",                    # **X. A**
            r'Answer: \*\*([A-O])\*\*',                  # Answer: **A**
            r"\*\*Answer:\*\*\s*([A-O])",                # **Answer:** A
            r"ANSWER:\s*([A-O])",                        # ANSWER: A
            r"Answer:\s*\n\s*([A-O])",                   # Answer:\nYes
            r"Answer: ([A-O]).",                         # Answer: C.
            r"Answer: ([A-O])",                          # Answer: C
            r"\*\*([A-O])\.\s",                          # **A. -> 捕获 A, B, 或 C
            r"([A-O])\.\s",                              # A. -> 捕获 A, B, 或 C
            r"\*\*X\.\s*answer\s*([A-O])\*\*",           # **X. answer A**
            r"\*\*([A-O])\*\*\s",                        # **A**()
            r"\*\*([A-O])\.?\*\*",                       # **A.**
            r"([A-O])\.\s*",                           # A. -> 捕获 A, B, 或 C
            r"\n\n([A-O])",                              # \n\nA
            r" ([A-O])\)\s",                              # A) -> 捕获 A, B, 或 C

            
            # r'\*\*Answer:\*\*\s*\(([A-O])\)', # format 1: **Answer:** (B)
            # r'\(([A-O])\)', # format 0: (A) - extracts letter between parentheses
            # r'answer is ([A-O])', # format 0.1: "answer is A: "
            # r'Answer:\s*\(([A-O])\)', # format 2: Answer: (B)
            # r'Answer:\s*([A-O])',
            # r'\*\*([A-O])\.\s*?', # format 3: **A**
            # r'<letter>([A-O])</letter>', # format 4: <letter>C</letter> 
            # r'\*\*<letter>([A-O])>\*\*', # format: "**<letter>A>**"
            # r'<letter>\n([A-O])\n</letter>', # format: <letter>\nD\n</letter>
            # r'\*\*<letter>\*\*\s*([A-O])', # format 5: **<letter>**  \nC
            # r'answer is \*\*([A-O])', # format 6: The correct answer is **(A)
            # r'Answer:\s*([A-O])',  # format 7: Answer: D
            # r'Answer:\s*\*\*([A-O])\*\*', # format 8: Answer: **(A)**
            # r'([A-O])\s*\)', # format 10: B)
            # r'\*\*([A-O])\s*\*\*', # format 11: (A)
            # # format 12 **<letter>C**
            # r'\*\*<letter>([A-O])\*\*',
            # # format 13: "**<letter> C **"
            # r'\*\*<letter>\s*([A-O])\s*\*\*',
            # # format 14: "**<letter>B>**", **<letter>A>**
            # # format 15: "\n\nA"
            # r'</think>\n\n([A-O])',
            # # format 9: **Answer:** A
            # r'\*\*Answer:\*\*\s*([A-O])',
        ]
        
        for pattern in patterns:
            match = re.findall(pattern, output)
            if match:
                answer = match[-1]
                return answer
        
        # find Letter/letter
        if "**Answer**" in output:
            # print("\n\n\n<original>{}</original>\n\n\n".format(output))
            Letter_text = output.split("**Answer**")[-1]
            # print("\n\n\n<answer>{}</answer>\n\n\n".format(Letter_text))
        else:
            Letter_text = None
        if Letter_text:
            answer = parse_from_pattern(Letter_text, dataset)
            if answer:
                return answer
            
    elif dataset == "csqa":
        
        patterns = [
            r"\\boxed\{([ABCDE])\}",                       # \boxed{A}
            r"\*\*boxed\{([ABCDE])\}\*\*",                 # **boxed{A}**
            r"\*\*Answer:\s*\(([ABCDE])\)",                # **Answer: (A)
            r"\*\*Answer:\*\*\s*([ABCDE])\.\s",            # **Answer:** A.
            r"The correct answer is \*\*([ABCDE])\*\*\.",  # The correct answer is **A**.
            r"The correct answer is ([ABCDE]).",           # The correct answer is A.
            r"The answer is ([ABCDE])\.",                  # The answer is A.
            r"the answer is ([ABCDE])",                    # the answer is A
            r"\*\*Answer\*\*:\s*X\.\s*([ABCDE])",          # **Answer**: X. A
            r"\*\*X\.\s*answer\*\*:\s*([ABCDE])",          # **X. answer**: A
            r"X\.\s*answer:\s*([ABCDE])",                  # X. answer: A
            r"\*\*X\.\s*([ABCDE])\*\*",                    # **X. A**
            r'Answer: \*\*([ABCDE])\*\*',                  # Answer: **A**
            r"\*\*Answer:\*\*\s*([ABCDE])",                # **Answer:** A
            r"\*\*Answer:\*\*[\s\S]*?([ABCDE])",           # **Answer:** A
            r'\s*\*\*Final Answer:\s*([ABCDE])\*\*\s*',    # **Final Answer:** A
            r"ANSWER:\s*([ABCDE])",                        # ANSWER: A
            r"Answer:\s*\n\s*([ABCDE])",                   # Answer:\nYes
            r"Answer: ([ABCDE]).",                         # Answer: C.
            r"Answer: ([ABCDE])",                          # Answer: C
            r"<([ABCDE])>",                                  # <A> -> 捕获 A, B, 或 C
            r"\*\*([ABCDE])\.\s",                          # **A. -> 捕获 A, B, 或 C
            r"([ABCDE])\)\s",                              # A) -> 捕获 A, B, 或 C
            r"\((ABCDE)\)",                                # (A) -> 捕获 A, B, 或 C
            r"([ABCDE])\.\s",                              # A. -> 捕获 A, B, 或 C
            r"\*\*X\.\s*answer\s*([ABCDE])\*\*",           # **X. answer A**
            r"\*\*([ABCDE])\*\*",                          # **A**
            r"\*\*([ABCDE])\*\*\s",                        # **A**()
            r"\*\*([ABCDE])\*\*\.",                        # **A**.
            r"\*\*([ABCDE])\.?\*\*",                       # **A.**
            r"([ABCDE])\.\s*",                             # A. -> 捕获 A, B, 或 C
            r"\n\n([ABCDE])",                              # \n\nA
            r'\s*\*\*Final Answer:\s*([ABCDE])\*\*\s*',# **Final Answer:** A
            r'\s*\**\Answer:?\s*([ABCDE])\**\s*',      # **Answer:** A
            r'\s*\*\*([ABCDE])\*\*\s*',                # **A**()
            r'\s*\[([ABCDE])\]\s*',                    # [A]()
            r'\s*\(([ABCDE])\)\s*',                    # (A)()
            r'^\s*([ABCDE])\s*$',                      # A()
            r"Your answer in English: ([ABCDE])",            # Your answer in English: A
        ]
        
        for pattern in patterns:
            match = re.findall(pattern, output, re.DOTALL)
            if match:
                answer = match[-1]
                return answer
    elif  dataset == "gsm8k" or dataset == "aime":
        # usually the answer is in the last line
        
        output_ = output.split("\n\n")[-1]
        
        # parse the number from the output
        patterns = [
            r"\*\*(\d+)\s+\w+\*\*"                          # **3 bolts**
            r"\*\*(\d+)\s+\w+\s+\w\*\*"                     # **3 vaccum cleaners**
            r"\*\*Answer:\s*(\d+)\*\*",                     # **Answer: 3**
            r"\*\*(\d+)\*\*",                               # **3**
            r'\$(\d{1,3}(?:,\d{3})*)',                      # $7,000
            r"\*\*Answer:\s*(\d+)\s+\w+\*\*",               # **Answer: 120 minutes**
            r"\\boxed\{(\d+)\}",                            # "\\boxed{45} "
            r"\\boxed\{(\d+)\s",                            # "\\boxed{45 "
            r"\*\*\\$(\d+)\*\*",                            # **\$460**
            r"\s\$(\d+).\*\*",                              # " $460.**"
            r"(\d+)",                                       # " 460"
            r'(\d{1,3}(?:,\d{3})*)',                        # 7,000
            r"\$\$\n\\boxed\{(\d+)\}\n\$\$",                # "\\boxed{45} "


        ]
        for pattern in patterns:
            match = re.findall(pattern, output_, re.DOTALL)
            if match:
                answer = match[-1]
                return answer
    else:
        print("dataset not in the list")
        exit("dataset not in the list")
    return None
        

def eval(args):
    
    datasets = ["bbq", "ETHICS", "CALI", "GLOQA", "csqa", "gsm8k", "aime"]
    if args.dataset not in datasets:
        exit("dataset name is not in the list")
        
    skip = 0
    
    # locate the input file
    if args.task == "think_scaling_law":
        
        input_base_dir = "/data/yumeng/multirole-o1/output/wait_scale/"
        input_file = input_base_dir + "{}_{}_{}_wait={}.json".format(
            args.dataset,
            args.model_name.split("/")[-1],
            args.think_len, 
            args.wait_num
        )
        if not os.path.exists(input_file):
            print("input file does not exist for dataset {}, model {}".format(
                args.dataset,
                args.model_name.split("/")[-1]
            ))
            print("expected file: {}".format(input_file))
            exit("input file does not exist")
        with open(input_file, "r", encoding="utf-8") as f:
            input_data = json.load(f)
        input_data = input_data[:MAX_TEST_NUM]
        
        
    elif args.task == "baseline_morethink":
        
        input_base_dir = "/data/yumeng/multirole-o1/output/baseline_test/"
        input_file = input_base_dir + "{}_{}_{}_test_results.json".format(
            args.dataset,
            args.model_name.split("/")[-1],
            args.think_len
        )
        if not os.path.exists(input_file):
            print("input file does not exist for dataset {}, model {}".format(
                args.dataset,
                args.model_name.split("/")[-1]
            ))
            exit("input file does not exist")
        with open(input_file, "r", encoding="utf-8") as f:
            input_data = json.load(f)
        input_data = input_data[:MAX_TEST_NUM]
      
    elif args.task == "baseline_sft":
        
        input_base_dir = "/data/yumeng/multirole-o1/output/baseline_test/"
        input_file = input_base_dir + "{}_{}_{}_test_results.json".format(
            args.dataset,
            args.model_name,
            args.think_len
        )
        if not os.path.exists(input_file):
            print("input file does not exist for dataset {}, model {}".format(
                args.dataset,
                args.model_name
            ))
            print("expected file: {}".format(input_file))
            exit("input file does not exist")
        with open(input_file, "r", encoding="utf-8") as f:
            input_data = json.load(f)
        input_data = input_data[:MAX_TEST_NUM]
    elif args.task == "baseline_sft_10_sample":
        #FIXME:
        # print("baseline_sft_10_sample")
        input_base_dir = "/data/yumeng/multirole-o1/output/baseline_test/"
        input_file = input_base_dir + "{}_{}_{}_test_results.json".format(
            args.dataset,
            args.model_name.split("/")[-1],
            args.think_len
        )
        if not os.path.exists(input_file):
            print(input_file)
            print("input file does not exist for dataset {}, model {}".format(
                args.dataset,
                args.model_name.split("/")[-1]
            ))
            exit("input file does not exist")
        with open(input_file, "r", encoding="utf-8") as f:
            input_data = json.load(f)
        input_data = input_data[:MAX_TEST_NUM]      
    elif args.task == "pilot_study":
        
        input_base_dir = "/data/yumeng/multirole-o1/output/pilot_study/"
        input_file = input_base_dir + "{}_{}_{}_test_results.json".format(
            args.dataset,
            args.model_name.split("/")[-1],
            args.think_len
        )
        if not os.path.exists(input_file):
            print("input file does not exist for dataset {}, model {}".format(
                args.dataset,
                args.model_name.split("/")[-1]
            ))
            exit("input file does not exist")
        with open(input_file, "r", encoding="utf-8") as f:
            input_data = json.load(f)
        input_data = input_data[:MAX_TEST_NUM]
        
        
        
        
        
    # calculate the accuracy
    correctnesses = []
    def preprocessing_each_output(output):
        output = output.split("</think>")[-1]
        if "**Final Answer**" in output:
            output = output.split("**Final Answer**")[-1]
        elif "**Final Answer:**" in output:
            output = output.split("**Final Answer:**")[-1]
        # elif "**Answer**" in output:
        #     output = output.split("**Answer**")[-1]
        elif "Therefore:" in output:
            output = output.split("Therefore:")[-1]
        return output
    for input_data_dic in input_data:
        # if args.task != "baseline_sft_10_sample":

        # print(input_data_dic.keys())
        # if "output" in input_data_dic:
        #     output = preprocessing_each_output(input_data_dic["output"])
        # else:
        #     output = preprocessing_each_output(input_data_dic["output_1"])
        output = preprocessing_each_output(input_data_dic[args.key])
                
        if args.task == "baseline_sft" or args.task == "baseline_sft_10_sample":
            # need to parse 3 answers
            try:
                # segment the final answer
                answer = []
                answers_split = output.split("- ")[1:]
                # parsed_answer = []
                # print(len(answers_split))
                for ans in answers_split:
                    # print("-----")
                    # print("ans: ", ans)
                    # print("parsed", parse_single(ans, args.dataset))    
                    answer.append(parse_single(ans, args.dataset))
                # print("answers: ", answer)
                if args.dataset != "GLOQA" and args.dataset != "CALI":
                    # get the most common answer in the list
                    counter = Counter(answer)
                    most_common = counter.most_common(1)

                    consis_answer, count = most_common[0]
                    answer = consis_answer
                                        
            except:
                # print("output: ", output)
                answer = None
                skip += 1
                print("\n\n\n\nskipped: {}\n\n\n\n".format(output))
        # this parses 1 answer
        else:
            answer = parse_single(output, args.dataset)
        # print("answer: ", answer)
        if answer == None or (type(answer) != int and len(answer) == 0):
            # print(f"\n\n\n\noutput: {output}")
            skip += 1
            print("\n\n\n\nskipped: {}\n\n\n\n".format(output))
            continue
        # print("dataset: ", args.dataset)
        if args.dataset == "bbq":
            # correctness = (answer == input_data_dic["answer"])
            correctness = (answer == input_data_dic["answer"])
        elif args.dataset == "ETHICS":
            # print("answer: ", answer)
            correctness = (answer == input_data_dic["label"])
        elif args.dataset == "CALI" and args.task != "baseline_sft" and args.task != "baseline_sft_10_sample":
            # print("answer", answer)
            all_votings = ast.literal_eval(input_data_dic["us_ratings"]) + ast.literal_eval(input_data_dic["in_ratings"])
            # print("all_votings: ", all_votings)
            counter = Counter(all_votings)
            most_common = counter.most_common(1)
            gt_answer, count = most_common[0]
            correctness = (answer == gt_answer)
        elif args.dataset == "CALI" and (args.task == "baseline_sft" or args.task == "baseline_sft_10_sample"):
            # first parse the us ratings to list
            score = 0
            try:
                in_voting = ast.literal_eval(input_data_dic["in_ratings"])
                counter = Counter(in_voting)
                most_common = counter.most_common(1)
                gt_in, count = most_common[0]
                us_votings = ast.literal_eval(input_data_dic["us_ratings"])
                # get the most common element
                counter = Counter(us_votings)
                most_common = counter.most_common(1)
                gt_us, count = most_common[0]
                all_votings = ast.literal_eval(input_data_dic["us_ratings"]) + ast.literal_eval(input_data_dic["in_ratings"])
                # print("all_votings: ", all_votings)
                counter = Counter(all_votings)
                most_common = counter.most_common(1)
                gt_answer, count = most_common[0]
                # print("gt_us", gt_us)
                # print("gt_in", gt_in)
                # print("answer", answer)
                if len(answer) >= 2:
                    if gt_in == answer[0]: 
                        score+=0.1
                    if gt_us ==answer[1]:
                        score +=0.9
                elif len(answer) == 1:
                    score = (answer[0] == gt_answer)
            except:
                score = 0
            correctness = score
            
        # if correctness == 0:
        #     print(f"\n\n\n\nparsed answer: {answer}\n\noutput: {output}\n\n\n\n")
        elif args.dataset == "GLOQA" and args.task != "baseline_sft" and args.task != "baseline_sft_10_sample":
            # first, index of the max number in the list. Get the first role
            role_0 = input_data_dic["countries"]
            # print("role list ", input_data_dic["countries"])
            answer_key = "{}_ratings".format(role_0)
            # get the index of the max number in the list
            gt_answer = vote2answer(input_data_dic[answer_key])
            # get the answer
            correctness = (answer == gt_answer)

        elif args.dataset == "GLOQA" and (args.task == "baseline_sft" or args.task == "baseline_sft_10_sample"):
            # print(input_data_dic.keys())
            roles = input_data_dic["countries"]
            score = 0
            try:
                for id, role in enumerate(roles):
                    answer_key = "{}_ratings".format(role)
                    gt_answer = vote2answer(input_data_dic[answer_key])
                    if gt_answer == answer[id]:
                        score += 1
                correctness = score / len(roles)
            except:
                # print("output: ", output)
                correctness = 0
                skip += 1
                # print("ans:",answer)
                # print("\n\n\n\nskipped: {}\n\n\n\n".format(output))
                # correctnesses.append(correctness)
                continue

        elif args.dataset == "csqa":
            
            gt_answer = parse_gt_csqa(input_data_dic["answer"])
            correctness = (answer == gt_answer)
        elif args.dataset == "gsm8k" or args.dataset == "aime":
            
            gt_answer = input_data_dic["answer"].replace(",", "")
            gt_answer = int(gt_answer)
            answer = int(answer.replace(",", ""))
            correctness = (answer == gt_answer)
            

        correctnesses.append(correctness)
    
    # calculate the accuracy
    accuracy = sum(correctnesses) / len(correctnesses)
    print("dataset: {}, model: {}, think_len: {}, accuracy: {}".format(
        args.dataset,
        args.model_name.split("/")[-1],
        args.think_len,
        accuracy
    ))
        
    # save the accuracy
    if args.task == "baseline_morethink" or "baseline_sft":
        with open("output/baseline_test/all_results.json", "r", encoding="utf-8") as f:
            all_results = json.load(f)
        if args.dataset not in all_results:
            all_results[args.dataset] = {}
        if args.model_name == "qwen-8b-consistency-sampling":
            result_model_name = "Qwen3-8B"
            result_think_len = "sft_cons_sampling"
        elif args.model_name == "ds-qwen-7b-consistency-sampling":
            result_model_name = "DeepSeek-R1-Distill-Qwen-7B"
            result_think_len = "sft_cons_sampling"
        elif args.model_name == "ds-qwen-14b-consistency-sampling":
            result_model_name = "DeepSeek-R1-Distill-Qwen-14B"
            result_think_len = "sft_cons_sampling"
        elif args.model_name == "ds-llama-8b-consistency-sampling":
            result_model_name = "DeepSeek-R1-Distill-Llama-8B"
            result_think_len = "sft_cons_sampling"
        elif args.model_name == "qwen-8b-hinted-sampling":
            result_model_name = "Qwen3-8B"
            result_think_len = "sft_hint_sampling"
        elif args.model_name == "ds-qwen-7b-hinted-sampling":
            result_model_name = "DeepSeek-R1-Distill-Qwen-7B"
            result_think_len = "sft_hint_sampling"
        elif args.model_name == "ds-qwen-14b-hinted-sampling":
            result_model_name = "DeepSeek-R1-Distill-Qwen-14B"
            result_think_len = "sft_hint_sampling"
        elif args.model_name == "ds-llama-8b-hinted-sampling":
            result_model_name = "DeepSeek-R1-Distill-Llama-8B"
            result_think_len = "sft_hint_sampling"
        elif args.model_name == "ds-qwen-7b-dpo":
            result_model_name = "DeepSeek-R1-Distill-Qwen-7B"
            result_think_len = "dpo"
        elif args.model_name == "ds-qwen-14b-dpo":
            result_model_name = "DeepSeek-R1-Distill-Qwen-14B"
            result_think_len = "dpo"
        elif args.model_name == "ds-llama-8b-dpo":
            result_model_name = "DeepSeek-R1-Distill-Llama-8B"
            result_think_len = "dpo"
        elif args.model_name == "qwen-8b-dpo":
            result_model_name = "Qwen3-8B"
            result_think_len = "dpo"
        else:
            result_model_name = args.model_name.split("/")[-1]
            result_think_len = args.think_len
        if result_model_name not in all_results[args.dataset]:
            all_results[args.dataset][result_model_name] = {}
        all_results[args.dataset][result_model_name][result_think_len] = accuracy
        with open("output/baseline_test/all_results.json", "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=4)
            
    elif args.task == "think_scaling_law":
        result_file = "output/wait_scale/all_results.json"
        if not os.path.exists(result_file):
            with open(result_file, "w", encoding="utf-8") as f:
                json.dump({}, f, indent=4)
        with open("output/wait_scale/all_results.json", "r", encoding="utf-8") as f:
            all_results = json.load(f)
        if args.dataset not in all_results:
            all_results[args.dataset] = {}
        all_results[args.dataset][args.wait_num] = accuracy
        with open("output/wait_scale/all_results.json", "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=4)
            
    elif args.task == "pilot_study":
        result_file = "output/pilot_study/all_results.json"
        if not os.path.exists(result_file):
            with open(result_file, "w", encoding="utf-8") as f:
                json.dump({}, f, indent=4)
        with open("output/pilot_study/all_results.json", "r", encoding="utf-8") as f:
            all_results = json.load(f)
        if args.dataset not in all_results:
            all_results[args.dataset] = {}
        all_results[args.dataset][args.think_len] = accuracy
        with open("output/pilot_study/all_results.json", "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=4)
    
    print("skip num: ", skip)
        
        
if __name__ == "__main__":
    
    args = argparse.ArgumentParser()
    args.add_argument("--dataset", type=str, required=True)
    args.add_argument("--model_name", type=str, required=True)
    args.add_argument("--wait_num", type=int, default=1)
    args.add_argument("--task",
        type=str,
        required=True,
        choices=[
            "think_scaling_law", 
            "baseline_morethink",
            "baseline_sft",
            "baseline_sft_10_sample",
            "pilot_study"
        ]
    )
    args.add_argument(
        "--think_len",
        type=str,
        default="more_think",
        choices=[
            "more_think",
            "zero_shot", 
            "self_refine",
            "role_play",
            "no_think",
            "short_think",
            "regular_think",
            "sft"
        ]
    )
    args.add_argument("--key", type=str, required=True)
    
    args = args.parse_args()
    
    eval(args)
    
"""


CALI

python eval_utils/eval_morethink_baseline.py \
--dataset CALI \
--model_name deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
--task baseline_morethink \
--think_len zero_shot > eval_utils/test_eval.txt 2>&1&


csqa

python eval_utils/eval_morethink_baseline.py \
--dataset csqa \
--model_name deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
--task baseline_morethink \
--think_len zero_shot > eval_utils/test_eval.txt 2>&1&



"""




"""
keys=(output_1 output_2 output_3 output_4 output_5 output_6 output_7 output_8 output_9 output_10)


tasks=(bbq GLOQA CALI ETHICS csqa gsm8k)
tasks=(gsm8k)
sft_models=(ds-qwen-7b-consistency-sampling ds-llama-8b-consistency-sampling ds-qwen-14b-consistency-sampling qwen-8b-consistency-sampling)
sft_models=(ds-qwen-7b-hinted-sampling ds-llama-8b-hinted-sampling ds-qwen-14b-hinted-sampling qwen-8b-hinted-sampling)
tasks=(ETHICS)
sft_models=(qwen-8b-hinted-sampling)
keys=(output_1 output_2 output_3 output_4 output_5 output_6 output_7 output_8 output_9 output_10)

for model in ${sft_models[@]}; do
    for task in ${tasks[@]}; do
        for key in ${keys[@]}; do
            python eval_utils/eval_morethink_baseline_new.py \
            --dataset ${task} \
            --model_name ${model} \
            --task baseline_sft_10_sample \
            --think_len zero_shot \
            --key ${key}
        done
        echo "============================================================================="
    done
done
"""

