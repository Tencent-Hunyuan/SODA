# Exact caption-judge prompts

These templates are used by the repository scorers. Placeholders are substituted with each task's text; the scoring rules are in [evaluation_rules.md](evaluation_rules.md).

## score_omni_cloze.py: SYSTEM_PROMPT

````text
You are a helpful assistant.
````

## score_omni_cloze.py: INPUT_PROMPT_TEMPLATE

````text
You will be given two inputs:  
1. A cloze (fill-in-the-blank) task, consisting of a passage describing a scene, with {number} blanks. Each blank has 5 possible choices (A-D are specific contents, E means "not given").  
2. A caption ( {modality} description of the scene).

Your task:  
- Carefully read the caption and use it to determine the correct answer for each blank.  
- If the caption mentions the information corresponding to a blank, choose the matching option (A-D).  
- If the caption does NOT mention that detail and it cannot be reasonably inferred from the given information, choose E ("not given").  
- Only use general/common knowledge reasoning if it is strongly justified (for example, hearing a V10 engine can suggest a roadster).  
- Unless the information is fully certain, do NOT guess.  
- For each blank, output the letter (A/B/C/D/E) along with the answer.  
- Output the final answer as a JSON object where keys are the blank numbers (as strings) and values are the option letters with the answer. 
- Do NOT include any explanation or extra text in your output. 

**Output format example:**
```json
{{
    "1": "A: xxx",
    "2": "E: xxx",
    "3": "D: xxx"
    // ... until {number}
}}
```

Now process the following input:

Cloze passage:
{cloze}

Caption:
{prediction}

Output:
````

## score_vcapsbench_omni.py: EVAL_PROMPT

````text
You are good at TextQA, capable of answering user questions based on provided textual content. The user will supply a piece of text, which is a caption describing the content of a video or image. Your task is to answer the user's question based on this caption. Please respond using the following format:
Answer@@@Detailed Analysis

Format Analysis:
Answer: Indicate whether the answer to the user's question is "Yes" "No" or "Unanswerable",
Detailed Analysis: Provide a detailed analysis supporting your conclusion.
If the caption does not contain enough information to answer the user's question, respond with "Unanswerable" and provide an explanation for your inability to answer.

Example:
Caption: "A group of people are playing soccer in a park on a sunny day."
User's Question: "Is it raining in the video?"
Response must:
No@@@The caption describes the scene as taking place on a sunny day, which implies that it is not raining.

Your Task:
The caption for the video/image is as follows: "{caption}"
The user's question is: "{question}"

Please ensure that your response adheres to the structured format provided, as "Answer@@@Detailed Analysis" (The answer can only be one of "Yes", "No" or "Unanswerable"). Don't use any prefixes, just answer directly.
````

## score_ugc_videocap.py: JUDGE_PROMPT

````text
You are an expert evaluator for video captioning quality. You will be given:
1. A model-generated caption describing a video.
2. A ground-truth question and answer about the video.

Your task: Evaluate how well the model caption covers the information in the ground-truth answer.

Score from 1 to 10:
- 10: The caption perfectly captures all details in the ground-truth answer.
- 7-9: The caption covers most key information with minor omissions.
- 4-6: The caption partially covers the information.
- 1-3: The caption barely or does not cover the information.

Model Caption:
"{caption}"

Question: {question}
Ground-Truth Answer: {gt_answer}

Respond with ONLY a single integer score (1-10), nothing else.
````

## score_ugc_videocap.py: JUDGE_PROMPT_MCQ

````text
You are an expert evaluator for video understanding. You will be given:
1. A model-generated caption describing a video.
2. A multiple-choice question about the video with the correct answer.

Your task: Based on the model caption, determine if the caption contains enough information to correctly answer the question.

Score from 1 to 10:
- 10: The caption clearly and unambiguously supports the correct answer.
- 7-9: The caption mostly supports the correct answer with some ambiguity.
- 4-6: The caption partially supports the correct answer.
- 1-3: The caption does not support or contradicts the correct answer.

Model Caption:
"{caption}"

Question: {question}
Options: {options}
Correct Answer: {gt_answer}

Respond with ONLY a single integer score (1-10), nothing else.
````

## score_ugc_videocap.py: JUDGE_PROMPT_OCR

````text
You are an expert evaluator for video captioning quality. You will be given:
1. A model-generated caption describing a video.
2. A list of on-screen text (OCR) that appears in the video.

Your task: Evaluate how well the model caption captures the on-screen text content.

Score from 1 to 10:
- 10: The caption mentions all or nearly all of the on-screen text accurately.
- 7-9: The caption mentions most of the key on-screen text.
- 4-6: The caption mentions some of the on-screen text.
- 1-3: The caption barely or does not mention the on-screen text.

Model Caption:
"{caption}"

On-screen text (OCR ground-truth):
{ocr_text}

Respond with ONLY a single integer score (1-10), nothing else.
````
