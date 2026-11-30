# Capability negotiation

The ConvNets lesson compares model architectures and their capabilities. This standalone simulation uses capability sets to illustrate how a client chooses among features offered by a server before dispatch. The sets are fixed local data, and the example sends no network requests or model calls.

The client offers `tools` and `resources`. The server offers `tools` and `prompts`. Their intersection contains only `tools`. The example dispatches `tools` and rejects `resources` before dispatch. The tests keep the original inline implementation as a baseline and check that extracting `negotiate` preserves return values, errors, and dispatch calls.

Run from the repository root with Python 3. The example and tests use only the standard library.

```bash
python3 lessons/4-ComputerVision/07-ConvNets/applied-labs/r38-t042/example.py
```

Expected output

```json
{"negotiated":["tools"],"dispatched":["tools"],"error":"capability was not negotiated: resources"}
```

Run the checks from the repository root.

```bash
python3 -m unittest discover -s lessons/4-ComputerVision/07-ConvNets/applied-labs/r38-t042 -p "test_*.py"
```
