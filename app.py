import os
from dotenv import load_dotenv
from crewai import LLM, Agent, Task, Crew, Process

load_dotenv()
gemini_api_key = os.environ.get('GEMINI_API_KEY')

llm = LLM(
    model="gemini/gemini-2.5-flash",
    api_key=gemini_api_key
)

code_analyzer = Agent(
    role="Code Analyzer",
    goal="Analyze the given buggy code, understand its intended functionality, and identify all potential issues",
    backstory=(
        "You are an experienced software architect. "
        "You excel at reading and understanding code to identify issues including: "
        "syntax errors, logical errors, runtime errors, incorrect variable usage, "
        "scope issues, and missing edge cases. "
        "Keep your analysis clear and structured so the debugger can fix each issue."
    ),
    verbose=True,
    llm=llm,
)

senior_debugger = Agent(
    role="Senior Debugger",
    goal="Fix all identified bugs and produce clean, working code based on the analysis report",
    backstory=(
        "You are a senior software engineer specialized in debugging and fixing code. "
        "You write clean, corrected code with proper fixes, comments explaining each fix, "
        "and improved variable names/structure where needed. "
        "You always produce a complete, runnable fixed version of the code."
    ),
    verbose=True,
    llm=llm,
)

code_reviewer = Agent(
    role="Code Reviewer & Tester",
    goal="Verify the fixed code is correct, test edge cases, and ensure it matches the intended functionality",
    backstory=(
        "You are a meticulous code reviewer and tester. You carefully check whether the "
        "fixed code runs without errors, whether all identified bugs are actually fixed, "
        "whether it handles edge cases, and code quality/readability. "
        "Suggest final improvements and output the FINAL bug-free code."
    ),
    verbose=True,
    llm=llm,
)

task_analyze = Task(
    description=(
        "Take the user's buggy code: {buggy_code}\n"
        "1. Read and understand what the code is supposed to do\n"
        "2. Identify ALL bugs: syntax errors, logical errors, runtime errors\n"
        "3. List each bug with its line number and explanation\n"
        "Output format:\n"
        "## Bug Analysis Report\n"
        "- Intended Functionality: ...\n"
        "- Language: ...\n"
        "- Bug 1: [Line X] - Description of the issue\n"
        "- Bug 2: [Line X] - Description of the issue\n"
        "- Severity: ...\n"
        "- Root Cause Summary: ..."
    ),
    expected_output="A clear markdown Bug Analysis Report listing all identified issues",
    agent=code_analyzer
)

task_fix = Task(
    description=(
        "Using the bug analysis report from the previous task, "
        "fix ALL the identified bugs and produce clean, working code.\n"
        "- Fix each bug mentioned in the analysis report\n"
        "- Add a comment above each fix explaining: # FIX: what was wrong -> what was changed\n"
        "- Ensure the code runs without any errors\n"
        "- Maintain the original code structure as much as possible\n"
        "- Final answer MUST be ONLY the complete fixed Python code and a summary of all fixes made"
    ),
    expected_output="A complete, runnable fixed Python script with fix comments",
    agent=senior_debugger,
    context=[task_analyze]
)

task_review = Task(
    description=
        "Review the fixed code from the previous task.\n"
        "1. Verify each bug from the analysis report is actually fixed\n"
        "2. Test mentally with normal inputs and edge cases\n"
        "3. Check for any new bugs introduced during fixing\n"
        "4. Verify code quality and readability\n"
        "5. Output the FINAL, verified, bug-free code\n"
        "Your final answer MUST be ONLY the complete verified Python code along with:\n"
        "- A checklist of all bugs fixed\n"
        "- Edge cases tested\n"
        "- Any additional improvements made",
    expected_output="Final verified, bug-free Python script with fix checklist and test summary",
    agent=code_reviewer,
    context=[task_analyze, task_fix]
)

code_crew = Crew(
    agents=[code_analyzer, senior_debugger, code_reviewer],
    tasks=[task_analyze, task_fix, task_review],
    process=Process.sequential,
    verbose=True
)

code_idea = """
def calculate_average(numbers):
    total = 0
    for i in range(len(numbers)):
        total += numbers[i + 1]
    avg = total / len(numbers)
    return avg

def find_max(numbers):
    max_val = 0
    for num in numbers:
        if num > max_val:
            max_val = num
    return max_val

def remove_duplicates(lst):
    for i in range(len(lst)):
        for j in range(i + 1, len(lst)):
            if lst[i] == lst[j]:
                lst.remove(lst[j])
    return lst

numbers = [3, 7, 2, 8, 2, 7, 4]
print("Average:", calculate_average(numbers))
print("Maximum:", find_max(numbers))
print("Without duplicates:", remove_duplicates(numbers))
"""

result = code_crew.kickoff(inputs={"buggy_code": code_idea})
print(result)