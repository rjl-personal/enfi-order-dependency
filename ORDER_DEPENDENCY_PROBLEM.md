# Order Dependency Problem

The order dependency problem as described in this paper is actually a token bias
problem.  When presented with a multiple choice question (MCQ), where the answers are
denoted by letter tokens (A, B, C, D, etc.) LLMs seem to prefer a specific token
over the others.  This presents a bias that can result in the LLM providing an
incorrect answer to an MCQ.  The paper described a process where the LLM was
asked an MCQ and then the probability distribution of the next token was
retrieved.  

Of note the paper explicitly described how it removed tokens entirely and that
dramatically improved the accuracy of the results.  It also discussed how moving
the tokens to different answers did not have a significant impact on the
accuracy / bias of the LLM.  This means that if the answers were re-ordered but the
token associated with each answer was unchanged, the bias still existed. 

The paper goes on to describe how a debiasing technique was developed that
calculated the prior bias of the LLM and then normalized the answers of subsequent
probability distributions of answers based on this prior bias.  The paper also
notes that the prior bias of each LLM seems to be stable across all samples and
domains.  So it is not necessary to ask every question for n! permutations of
answers.  Only a small subset of questions need to be asked in order to
determine the prior.  Once the prior is known it can be divided out of the
probability distribution of the answer tokens. 

Beyond MCQs this bias could also manifest in other areas where single token
responses are requested.  One area of consideration is during an interview
process where job candidates could be assigned a token.  If the LLM has a bias
for a specific token then it may not choose the most qualified candidate.  A
similar bias could exist for judging sporting events or other contests where
the participants are judged based on their subjective performance.

The area of contest judging is particularly interesting because not only does it
have a subjective component, the LLM may present other biases based on the
participant's name or other unrelated attributes.  In an effort to remove bias
when designing an AI based solution for judging certain contests, there may be a
tendency to assign each participant a token in an effort to remove any bias that
the LLM may have for certain inconsequential attributes of a participant, such
as name. Ironically this may end up having the opposite effect, all while the
etiology or even existence of the bias may go undiscovered.

The debiasing approach presented in the paper may be able to increase accuracy
in such a situation because it determines the biases for a specific token/letter
without consideration to the correct answer. 
