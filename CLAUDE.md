# cursor-agent: working rules

## Producer and consumer: check what kind of output you consume

Before writing code, a test or a check that consumes something, ask: **is the producer
deterministic or not?**

- **Deterministic producer** (a database, an API with a schema, arithmetic, a status code, our
  own code): fixed checks are right.
- **Non-deterministic producer** (an AI model, or a live page or person whose words vary): the same
  input can give a different answer each time. Do not decide what its content means with fixed
  checks: no string or number equality, regex, keyword list, allow-list of phrasings, or strike
  counter. Use another AI model, or yourself, to judge the intent and whether the evidence supports
  it.

When you consume AI output:

1. Judge meaning with a model, and give it the evidence the producer actually saw, in order, not a
   later snapshot of something that changes.
2. An AI judge is also non-deterministic. Treat its verdict as advice with a reason, allow "cannot
   tell", and do not turn one verdict, or a count of them, into a hard failure.
3. Fixed checks stay for facts: valid JSON or schema, permissions, money, Stop, time and credit
   limits, whether a side effect happened. They check the envelope, never the meaning.
4. Test it the same way: many runs, scored by a judge, old against new. One pass or one failure
   proves nothing, and a retry that hides a failure is not a pass.
5. Do not patch one wording, one site or one failure with another fixed rule. If you are adding a
   special case for what a model said, stop: this rule is being broken.
