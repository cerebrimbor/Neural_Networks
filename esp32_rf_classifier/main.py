"""
Frequency-Sweep Inductive Metal / Object Classifier for ESP32-S3 (MicroPython)
Direct port of the 3-layer sigmoid neural network + gradient descent (iamtrask Part 1 & 2)
with a live potentiometer-controlled learning rate (alpha).

Hardware:
  - ESP32-S3 (I2C to Si5351A, ADC1 for envelope detector, ADC2/ADC1 for alpha pot)
  - Si5351A CLK0 -> series R -> LC search coil (26 AWG + cap) -> envelope detector -> ADC
"""

import math
import time
import urandom
from machine import I2C, Pin, ADC


I2C_SDA_PIN = 8
I2C_SCL_PIN = 9
SENSOR_ADC_PIN = 4
ALPHA_POT_PIN = 5


SWEEP_FREQS_HZ = [
    60_000,
    90_000,
    120_000,
    150_000,
    180_000,
    210_000,
    250_000,
    300_000,
]

CLASS_NAMES = ["Empty", "Ferrous (Steel)", "Non-Ferrous (Al/Cu)"]
HIDDEN_DIM = 16


class Si5351A:
    ADDR = 0x60

    def __init__(self, i2c, xtal_hz=25_000_000):
        self.i2c = i2c
        self.xtal_hz = xtal_hz

        self._w(3, 0xFF)

        self._w(183, 0xD2)

        for reg in (16, 17, 18):
            self._w(reg, 0x80)


        self._write_regs(26, [0x00, 0x01, 0x00, 0x0A, 0x00, 0x00, 0x00, 0x00])

        self._w(16, 0x4F)

        self._w(177, 0xA0)

        self._w(3, 0xFE)

    def _w(self, reg, val):
        self.i2c.writeto_mem(self.ADDR, reg, bytes([val & 0xFF]))

    def _write_regs(self, start_reg, values):
        self.i2c.writeto_mem(self.ADDR, start_reg, bytes(values))

    def set_freq_hz(self, freq_hz):
        """Set CLK0 frequency between ~40 kHz and ~1 MHz using PLLA=600 MHz and R_DIV=8."""


        eff_pll = (self.xtal_hz * 24) // 8
        div = max(8, min(2048, eff_pll // int(freq_hz)))
        p1 = 128 * div - 512
        r_div_code = 3
        regs = [
            0x00,
            0x01,
            (r_div_code << 4) | ((p1 >> 16) & 3),
            (p1 >> 8) & 0xFF,
            p1 & 0xFF,
            0x00,
            0x00,
            0x00,
        ]
        self._write_regs(42, regs)

    def output_enable(self, enable=True):
        self._w(3, 0xFE if enable else 0xFF)


i2c = I2C(0, scl=Pin(I2C_SCL_PIN), sda=Pin(I2C_SDA_PIN), freq=400_000)
si = Si5351A(i2c)

sensor_adc = ADC(Pin(SENSOR_ADC_PIN))
sensor_adc.atten(ADC.ATTN_11DB)

alpha_adc = ADC(Pin(ALPHA_POT_PIN))
alpha_adc.atten(ADC.ATTN_11DB)


def read_adc_avg(adc, samples=16):
    total = 0
    for _ in range(samples):
        total += adc.read_u16()
    return total / (samples * 65535.0)


def read_alpha():
    """Map potentiometer (0..1) logarithmically to alpha in [0.005 .. 20.0]."""
    norm = read_adc_avg(alpha_adc, samples=8)

    return 10.0 ** (-2.3 + 3.6 * norm)


def read_spectrum():
    """Sweep Si5351A across SWEEP_FREQS_HZ and return normalized 8-element feature vector."""
    raw = []
    for f in SWEEP_FREQS_HZ:
        si.set_freq_hz(f)
        time.sleep_ms(3)
        raw.append(read_adc_avg(sensor_adc, samples=12))
    return raw


def sigmoid(x):
    if x < -60.0:
        return 0.0
    if x > 60.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-x))


def sigmoid_output_to_derivative(output):
    return output * (1.0 - output)


def rand_weight():

    return (urandom.getrandbits(16) / 32768.0) - 1.0


class ThreeLayerNN:
    def __init__(self, input_dim, hidden_dim, output_dim):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.synapse_0 = [
            [rand_weight() for _ in range(hidden_dim)]
            for _ in range(input_dim + 1)
        ]
        self.synapse_1 = [
            [rand_weight() for _ in range(output_dim)]
            for _ in range(hidden_dim)
        ]

    def forward(self, x):
        layer_0 = x + [1.0]
        layer_1 = [
            sigmoid(sum(layer_0[i] * self.synapse_0[i][h] for i in range(self.input_dim + 1)))
            for h in range(self.hidden_dim)
        ]
        layer_2 = [
            sigmoid(sum(layer_1[h] * self.synapse_1[h][o] for h in range(self.hidden_dim)))
            for o in range(self.output_dim)
        ]
        return layer_0, layer_1, layer_2

    def train_epoch(self, X, Y, alpha):
        """One full-batch gradient descent step (matches Part 2's exact update rule)."""
        n = len(X)

        grad_0 = [[0.0] * self.hidden_dim for _ in range(self.input_dim + 1)]
        grad_1 = [[0.0] * self.output_dim for _ in range(self.hidden_dim)]
        total_abs_err = 0.0

        for idx in range(n):
            layer_0, layer_1, layer_2 = self.forward(X[idx])
            target = Y[idx]


            layer_2_delta = []
            for o in range(self.output_dim):
                err = layer_2[o] - target[o]
                total_abs_err += abs(err)
                layer_2_delta.append(err * sigmoid_output_to_derivative(layer_2[o]))


            layer_1_delta = []
            for h in range(self.hidden_dim):
                err_h = sum(layer_2_delta[o] * self.synapse_1[h][o] for o in range(self.output_dim))
                layer_1_delta.append(err_h * sigmoid_output_to_derivative(layer_1[h]))


            for h in range(self.hidden_dim):
                for o in range(self.output_dim):
                    grad_1[h][o] += layer_1[h] * layer_2_delta[o]
            for i in range(self.input_dim + 1):
                for h in range(self.hidden_dim):
                    grad_0[i][h] += layer_0[i] * layer_1_delta[h]


        scale = alpha / n
        for h in range(self.hidden_dim):
            for o in range(self.output_dim):
                self.synapse_1[h][o] -= scale * grad_1[h][o]
        for i in range(self.input_dim + 1):
            for h in range(self.hidden_dim):
                self.synapse_0[i][h] -= scale * grad_0[i][h]

        return total_abs_err / (n * self.output_dim)


def main():
    nn = ThreeLayerNN(len(SWEEP_FREQS_HZ), HIDDEN_DIM, len(CLASS_NAMES))
    X_data = []
    Y_data = []

    print("\n=== ESP32-S3 RF Frequency-Sweep Neural Network ===")
    while True:
        print("\nMenu:")
        print("  1 - Live sweep monitor (tune coil/cap resonance)")
        print("  2 - Record training samples (10 per class)")
        print("  3 - Train on-device (live alpha from potentiometer!)")
        print("  4 - Live object classification")
        print("  5 - Reset weights")
        choice = input("Select [1-5]: ").strip()

        if choice == "1":
            print("Press Ctrl+C to stop monitor...")
            try:
                while True:
                    s = read_spectrum()
                    a = read_alpha()
                    vals = " ".join("{:.3f}".format(v) for v in s)
                    print("Spectrum: [{}] | pot alpha={:.3f}".format(vals, a))
                    time.sleep_ms(250)
            except KeyboardInterrupt:
                pass

        elif choice == "2":
            X_data.clear()
            Y_data.clear()
            for c_idx, name in enumerate(CLASS_NAMES):
                input("Place '{}' over the coil and press Enter...".format(name))
                one_hot = [1.0 if i == c_idx else 0.0 for i in range(len(CLASS_NAMES))]
                for k in range(10):
                    sample = read_spectrum()
                    X_data.append(sample)
                    Y_data.append(one_hot)
                    time.sleep_ms(60)
                print("  Recorded 10 samples for '{}'.".format(name))
            print("Total dataset size: {} samples.".format(len(X_data)))

        elif choice == "3":
            if not X_data:
                print("Record samples first (option 2).")
                continue
            epochs = 800
            print("Training {} epochs. Turn the potentiometer to sweep alpha live!".format(epochs))
            for ep in range(1, epochs + 1):
                alpha = read_alpha()
                err = nn.train_epoch(X_data, Y_data, alpha)
                if ep % 25 == 0 or ep == 1:
                    print("epoch={:4d} | alpha={:6.3f} | mean_abs_err={:.5f}".format(ep, alpha, err))

        elif choice == "4":
            print("Live classification (Ctrl+C to stop)...")
            try:
                while True:
                    x = read_spectrum()
                    _, _, probs = nn.forward(x)
                    best = max(range(len(probs)), key=lambda i: probs[i])
                    p_str = " ".join("{:.2f}".format(p) for p in probs)
                    print("Pred: {:20s} | probs=[{}]".format(CLASS_NAMES[best], p_str))
                    time.sleep_ms(200)
            except KeyboardInterrupt:
                pass

        elif choice == "5":
            nn = ThreeLayerNN(len(SWEEP_FREQS_HZ), HIDDEN_DIM, len(CLASS_NAMES))
            print("Weights re-initialized.")


if __name__ == "__main__":
    main()
