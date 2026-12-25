# Wiring Guide — ESP32-S3 Frequency-Sweep Metal / Object Classifier

## 1. Digital & Control Connections

| Module / Part | Pin | ESP32-S3 Pin | Notes |
|---|---|---|---|
| **Si5351A** | `VIN` / `3V3` | `3V3` | 3.3V logic |
| **Si5351A** | `GND` | `GND` | Common ground |
| **Si5351A** | `SDA` | `GPIO 8` | I2C data (change `I2C_SDA_PIN` if needed) |
| **Si5351A** | `SCL` | `GPIO 9` | I2C clock (change `I2C_SCL_PIN` if needed) |
| **Potentiometer** | Outer pins | `3V3` and `GND` | Any value 1 kΩ – 100 kΩ works |
| **Potentiometer** | Wiper (middle) | `GPIO 5` | Live learning rate `alpha` (`0.005` – `20.0`) |

---

## 2. Search Coil & Analog Front-End

### Step A — Wind the Coil
- Wind **25–35 turns** of your **26 AWG enamelled copper wire** around a ~4 cm diameter form (pill bottle, PVC tube, or cardboard ring). Tape it so it holds its shape, and scrape/sand the enamel off both wire ends.
- Put a **10 nF – 47 nF** capacitor in parallel with the coil to form an LC tank. With ~30 turns (~40–80 µH) and 22 nF, resonance lands right around **120–170 kHz** (dead center of `SWEEP_FREQS_HZ`).

### Step B — Minimal 5-Minute Hookup (Try This First!)
```text
Si5351A CLK0 ──[ 1 kΩ ]──┬──── LC Tank (Coil || Cap) ──── GND
                         │
                         ├──[ BC547B as diode: Base+Collector tied, Emitter out ]──┬──[ 10 kΩ ]──> ESP32-S3 GPIO 4 (ADC)
                                                                                   │
                                                                                [ 100 nF ]  (envelope cap)
                                                                                   │
                                                                                [ 100 kΩ ]  (bleed resistor)
                                                                                   │
                                                                                  GND
```
- **Why this works:** The Si5351A outputs a 3.3 Vpp square wave. Across the LC tank, voltage peaks sharply at resonance. Using the BC547B's base-emitter junction as a fast rectifier diode into the `100 nF || 100 kΩ` RC network turns the RF amplitude into a smooth DC voltage (0 – ~2.5 V) that is completely safe for the ESP32-S3 ADC.

### Step C — Optional NE5532 Gain Boost (If Your Signal Swing Is Small)
If Mode 1 shows very tiny changes (< 0.05) when you bring metal near the coil, insert one half of your **NE5532** between the envelope detector output and `GPIO 4`:
- Power the NE5532 from the ESP32-S3 **`5V` (VBUS)** pin and `GND`.
- Wire it as a simple **non-inverting DC amplifier** (gain = `1 + R2/R1`, e.g., `R1 = 10 kΩ`, `R2 = 33 kΩ` for ~4.3× gain).
- Add a **`10 kΩ` series resistor** (or a 2:1 resistor divider) before `GPIO 4` so the NE5532's output can never exceed 3.3 V on the ESP32-S3 ADC pin.

---

## 3. Quick Bring-Up Checklist
1. Flash MicroPython to the ESP32-S3 and upload `main.py` (via Thonny, `mpremote`, or VS Code).
2. Run **Option 1 (Live sweep monitor)** and watch the 8 numbers.
   - You should see a clear bump at one of the 8 frequencies (your LC resonance).
   - If the bump is at the very first or last bin, adjust `SWEEP_FREQS_HZ` in `main.py` (or swap the tank capacitor) so the peak sits near bins 3–5.
   - Bring a steel screw/key near the coil (peak shifts **down** in frequency) vs. aluminum foil or a copper coin (peak shifts **up** and drops in height).
3. Run **Option 2** to record 10 samples each of `Empty`, `Ferrous`, and `Non-Ferrous`.
4. Run **Option 3** to train on-device—turn the potentiometer while training to see the Part 2 $\alpha$ behavior (too small = crawls, sweet spot = fast drop, too large = oscillates/saturates).
5. Run **Option 4** for live real-time classification!
