# MCQ Evaluator

## Overview
The program demonstrates order dependency problem by asking the same question 4
times, rotating which letter (or token) the correct answer sits behind, and
measures whether accuracy changes.

If a model were purely reasoning about content, it would answer consistently
regardless of whether the correct option is labeled A, B, C, or D. The cyclic
permutation design isolates exactly that variable.

For a single question with 4 options, the 4 shifts guarantee that the correct
content appears at each letter position exactly once across the 4 calls.

## Output
Letter frequency chart shows the symptom: the model is gravitating toward
certain letters (e.g., A) more than the unbiased 25% baseline. This is purely a
count of which letters were selected, aggregated across all questions and all
permutations.

Accuracy per shift chart shows the consequence: accuracy drops or rises
depending on which shift is being evaluated. If the model over-selects A and
accuracy is highest in the shift where the correct content happens to land at A,
that's direct evidence the model is choosing by position rather than by
reasoning. The correct content didn't change — only its label did.

A random permutation design would work conceptually, but cyclic shifts have a
clean property: across the full dataset, every original option index (0, 1, 2,
3) appears at every letter position the same number of times. This means any
accuracy gap between shifts can't be explained by the underlying difficulty of
specific options — the distribution is perfectly balanced by construction.

In the sample output, you will see that the letter selection frequency is
weighted towards option D.  In order to ensure that the order of the options has
less of an impact and that the model is able to correctly identify the correct
answer regardless of which answer permutation is provided the "Correct Answer
Rate per Cyclic Shift" graph is provided as well.  

Unbiased: Letter frequency is close to 25% for each letter, and accuracy is
consistent across all 4 shifts. The model's correctness doesn't depend on which
letter the answer was assigned.

The program makes the bias quantitative and reproducible — you can re-run on
different MMLU subject CSVs and compare, or load the saved JSON to re-analyze
without burning more API calls.

The MMLU MCQ files in `mcq_dir` were copied from the ["Large Language Models Are Not Robust Multiple Choice Selectors" study](https://openreview.net/forum?id=shr9PXz7T0).



# Build and Run

## Environment
1. Create and enter a Python virtual environment:
```
$ mkvirtualenv -a . enfi_order_dep
```

2. Install Requirements:
```
$ pip install -r requirements.txt 
```

3. Set Anthropic API key:
```
export CLAUDE_API_KEY=<api key>
```


## Run
Run the mcq_evaluator against one of the MMLU set of MCQs in `mcq_dir`:
```
python mcq_evaluator.py --file global_facts_test.csv
```

Load a previously run set of MCQs and generate graphs:
```
python mcq_evaluator.py --load global_facts_dev_claude-sonnet-4-6_20260508_135355.json
```

Note the program will automatically open the analysis plot, and remain blocked
until the plot is closed.


## Notes
Of note, the assignment for the program was to explore the sensitivity of the
order dependency problem.  In the referenced study, the authors used only 5% of
the questions in order to determine the bias.   I found that this did not seem
sufficient and, in fact, produced different results when run with 5 vs 100
questions.   While the paper asserts that the PriDe approach can be trained with
5% of the questions in a given domain, it seems that may not be the case.

The more questions asked the more the model showed bias.  This is an area that
might be worth exploring further.

Also, in this example, the Anthropic model is used.  This model does not provide
next token probability distribution as discussed in the paper.  However, given
a suitable prompt the program does demonstrate the order dependency problem.

Finally, I did find that some subject domains did not show as much letter/token
bias as others.  There does seem to be a correlation between the correct answer
rate and the Letter Selection Frequency, such that the Letter Selection Frequency
bias seems more prominent (more present) the lower the Correct Answer Rate.  I
am curious why this is, and is probably another topic for future exploration.
One thought is that perhaps when the LLM does not "know" the correct answer it
falls back to a token/letter bias.

See the comparison below:


### Global Facts
![GlobalFacts](sample_results/global_facts_test_bias.png)

### Medical Genetics
![MedicalGenetics](sample_results/medical_genetics_test_bias.png)
