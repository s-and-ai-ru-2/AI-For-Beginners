# Single perceptron update

The neural networks lesson builds on the perceptron as a binary classifier. This lab runs one update using a local adapter that provides a fixed training record. The mock demonstrates how to supply data through a callable. It provides no evidence about a remote service’s schema, authentication, latency, or reliability.

The local adapter returns features `[1, 2]` and target `1`. Starting weights `[0, 0]` and bias `0` give score `0`. A strictly positive score predicts class `1`. A score of zero or less predicts class `0`. Multiply `target - prediction` by the learning rate. At rate `1`, the adjustment is `1`, so the update adds `[1, 2]` to the weights and `1` to the bias.

Run from the repository root with Python 3. The example and tests use only the standard library.

```bash
python3 lessons/3-NeuralNetworks/04-OwnFramework/applied-labs/r38-t045/example.py
```

Expected output

```json
{"score":0,"prediction":0,"weights":[1,2],"bias":1}
```

Run the checks from the repository root.

```bash
python3 -m unittest discover -s lessons/3-NeuralNetworks/04-OwnFramework/applied-labs/r38-t045 -p "test_*.py"
```
