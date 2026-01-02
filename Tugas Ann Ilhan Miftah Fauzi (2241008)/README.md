# Program Artificial Neural Network (ANN)

Program sederhana untuk implementasi Artificial Neural Network menggunakan Python.

## File-file yang tersedia:

### 1. `ann_simple.py`
Implementasi dasar neural network dari scratch dengan:
- **Forward propagation**
- **Backward propagation (Backpropagation)**
- **Fungsi aktivasi Sigmoid**
- **Contoh kasus: XOR Problem**

**Cara menjalankan:**
```bash
python ann_simple.py
```

**Fitur:**
- Neural network 3 layer (input, hidden, output)
- Training dengan gradient descent
- Visualisasi loss (opsional)

---

### 2. `ann_classification.py`
Implementasi neural network untuk klasifikasi multi-class dengan:
- **Fungsi aktivasi ReLU** (hidden layers)
- **Fungsi aktivasi Softmax** (output layer)
- **Mini-batch training**
- **Contoh kasus: Klasifikasi 3 kelas (mirip Iris dataset)**

**Cara menjalankan:**
```bash
python ann_classification.py
```

**Fitur:**
- Neural network multi-layer yang fleksibel
- Data normalization
- Train-test split
- Evaluasi accuracy

---

## Requirements

```bash
pip install numpy matplotlib
```

## Konsep ANN yang Diimplementasikan:

1. **Feedforward Neural Network**
   - Propagasi data dari input ke output melalui hidden layers
   
2. **Backpropagation**
   - Algoritma untuk menghitung gradien dan update weights
   - Menggunakan chain rule untuk propagasi error

3. **Fungsi Aktivasi**
   - Sigmoid: untuk binary classification
   - ReLU: untuk hidden layers
   - Softmax: untuk multi-class classification

4. **Training Process**
   - Forward pass: hitung output
   - Calculate loss/error
   - Backward pass: hitung gradien
   - Update weights dan bias

5. **Gradient Descent**
   - Optimisasi weights menggunakan learning rate

## Struktur Neural Network

```
Input Layer → Hidden Layer(s) → Output Layer
     |              |                 |
   Weights       Activation        Activation
   + Bias        Function          Function
```

## Contoh Output:

### XOR Problem:
```
Input | Target | Prediksi | Rounded
[0 0] | 0      | 0.001234 | 0
[0 1] | 1      | 0.998765 | 1
[1 0] | 1      | 0.998543 | 1
[1 1] | 0      | 0.002341 | 0
```

### Klasifikasi:
```
Test Accuracy: 95.83%
```

## Referensi:
- Materi kuliah: 10-Neural Network.pdf
- Konsep: Feedforward, Backpropagation, Activation Functions
