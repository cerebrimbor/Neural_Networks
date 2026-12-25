# Neural Networks

A collection of small NumPy neural-network examples and an ESP32-S3 frequency-sweep classifier prototype. The examples demonstrate sigmoid activations, backpropagation, hidden layers, and learning-rate effects.

## Contents

- `Layer_neural.py` — single-layer binary classifier example.
- `2_layer_neural.py` — one-layer sigmoid network trained on a small binary dataset.
- `3_layer_neural.py` — two-layer network trained on XOR.
- `improved_3_layer_neural.py` — compares several learning rates on XOR.
- `parameterization_increasing_backlayers.py` — explores a larger hidden layer and learning rates.
- `esp32_rf_classifier/` — MicroPython application for frequency-sweep sensing, on-device training, and live classification, plus its wiring guide.

## Run the NumPy examples

Use Python 3 with NumPy installed:

```bash
python -m pip install numpy
python 3_layer_neural.py
```

Run any of the other top-level scripts in the same way. The training examples print their predictions and/or training error.

## ESP32-S3 classifier

The embedded program is `esp32_rf_classifier/main.py`. It targets an ESP32-S3 running MicroPython and uses a Si5351A frequency synthesizer, an analog envelope detector, and a potentiometer for the learning rate. See [`esp32_rf_classifier/WIRING.md`](esp32_rf_classifier/WIRING.md) for pin assignments and bring-up steps. Upload `main.py` to the board using Thonny, `mpremote`, or another MicroPython workflow.

The default GPIO assignments and sweep frequencies are configured near the top of `main.py`; adapt them to your hardware. Ensure the analog signal presented to an ESP32-S3 ADC pin stays within the board's permitted voltage range.
