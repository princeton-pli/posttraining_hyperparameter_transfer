
# Scaling LM Posttraining

## Graph data

Example:
```    {
  "question": "Alex is a fobarus. Every gicetus is a... Is Alex a fobarus or gicetus?",
  "answer": "Alex is a fobarus.",
  "steps": ["Alex is a cobimus.", "Every cobimus is a fobarus."],
  "response": "Alex is a cobimus.\nEvery cobimus is a fobarus.\n### Alex is a fobarus.",
  "idx_to_symbol": ["Alex", "Bob", "cobimus", "fobarus", ...],
  "edges": [[0, 2], [2, 3], ...],
  "root": 0,
  "target": 3,
  "neg_target": 7
}``` 