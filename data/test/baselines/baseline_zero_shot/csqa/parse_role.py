"""
Each object entry in the json dataset is like this:
{
    "instruction": "Let's think from a diverse perspective to answer the question.\nRespond in the following format:\n<think>...</think>\n...",
    "input": "\nQuestion: Where might families decide on dinner together?\n(A) park\n(B) supermarket\n(C) funeral\n(D) wedding\n(E) hotel\nYour answer in English:<think>",
    "id": "f2b095c0972d3d69",
    "answer": "(B) supermarket",
    "custom_id": "csqa_Qwen3-8B_17",
    "role_content": " [Family chef, Restaurant manager, Food critic, Busy working parents]"
}
Now I want to parse the role_content and get the role list under the key "roles"
"""
import json
import re
import os
input_path = "/data/yumeng/multirole-o1/baseline_zero_shot/csqa/csqa_test_supervised_with_role.json"
output = {"roles": []}

# Read and parse the JSON file
with open(input_path, 'r') as f:
    data = json.load(f)

processed_data = []

for entry in data:
    # Extract the role_content
    role_content = entry.get("role_content", "")
    
    # Use regex to find all roles
    roles = re.findall(r'\[(.*?)\]', role_content)
    # Flatten the list of roles
    roles = [role for sublist in roles for role in sublist.split(",")]
    
    # If roles are found, split them by comma and strip whitespace
    if roles:    
        entry["roles"] = [role.strip() for role in roles]
        processed_data.append(entry)
        
    

# Save output to JSON
with open('csqa_test_supervised_with_role_.json', 'w') as f:
    json.dump(processed_data, f, indent=2, ensure_ascii=False)