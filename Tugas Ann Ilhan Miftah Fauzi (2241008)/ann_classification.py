"""
Program ANN untuk Klasifikasi Sederhana
Contoh: Klasifikasi bunga Iris (simplified version)

Ilhan Miftah Fauzi
2241008
Teknik Informatika (S-1)
"""

import numpy as np


class SimpleANN:
    """Neural Network sederhana untuk klasifikasi"""
    
    def __init__(self, layers, learning_rate=0.01):
        """
        Parameters:
        - layers: list berisi jumlah neuron di setiap layer
                  contoh: [4, 8, 3] = 4 input, 8 hidden, 3 output
        - learning_rate: learning rate untuk training
        """
        self.learning_rate = learning_rate
        self.weights = []
        self.biases = []
        
        # Inisialisasi weights dan biases untuk setiap layer
        for i in range(len(layers) - 1):
            w = np.random.randn(layers[i], layers[i+1]) * 0.5
            b = np.zeros((1, layers[i+1]))
            self.weights.append(w)
            self.biases.append(b)
    
    def relu(self, x):
        """Fungsi aktivasi ReLU"""
        return np.maximum(0, x)
    
    def relu_derivative(self, x):
        """Turunan ReLU"""
        return (x > 0).astype(float)
    
    def softmax(self, x):
        """Fungsi aktivasi Softmax untuk output layer"""
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=1, keepdims=True)
    
    def forward(self, X):
        """Forward propagation"""
        self.activations = [X]
        self.z_values = []
        
        # Propagasi melalui semua layer
        for i in range(len(self.weights)):
            z = np.dot(self.activations[-1], self.weights[i]) + self.biases[i]
            self.z_values.append(z)
            
            # Aktivasi: ReLU untuk hidden layers, Softmax untuk output
            if i < len(self.weights) - 1:
                a = self.relu(z)
            else:
                a = self.softmax(z)
            
            self.activations.append(a)
        
        return self.activations[-1]
    
    def backward(self, X, y):
        """Backward propagation"""
        m = X.shape[0]
        
        # Gradien untuk output layer
        delta = self.activations[-1] - y
        
        # Update weights dari belakang
        for i in range(len(self.weights) - 1, -1, -1):
            # Hitung gradien
            dw = np.dot(self.activations[i].T, delta) / m
            db = np.sum(delta, axis=0, keepdims=True) / m
            
            # Update weights dan biases
            self.weights[i] -= self.learning_rate * dw
            self.biases[i] -= self.learning_rate * db
            
            # Propagasi error ke layer sebelumnya
            if i > 0:
                delta = np.dot(delta, self.weights[i].T) * self.relu_derivative(self.z_values[i-1])
    
    def train(self, X, y, epochs=1000, batch_size=32, verbose=True):
        """Training dengan mini-batch"""
        n_samples = X.shape[0]
        history = []
        
        for epoch in range(epochs):
            # Shuffle data
            indices = np.random.permutation(n_samples)
            X_shuffled = X[indices]
            y_shuffled = y[indices]
            
            # Mini-batch training
            for i in range(0, n_samples, batch_size):
                X_batch = X_shuffled[i:i+batch_size]
                y_batch = y_shuffled[i:i+batch_size]
                
                # Forward dan backward
                self.forward(X_batch)
                self.backward(X_batch, y_batch)
            
            # Hitung accuracy
            if epoch % 100 == 0 or epoch == epochs - 1:
                predictions = self.predict(X)
                accuracy = np.mean(predictions == np.argmax(y, axis=1)) * 100
                history.append(accuracy)
                
                if verbose:
                    print(f"Epoch {epoch}/{epochs} - Accuracy: {accuracy:.2f}%")
        
        return history
    
    def predict(self, X):
        """Prediksi kelas"""
        output = self.forward(X)
        return np.argmax(output, axis=1)


# Contoh penggunaan dengan data sederhana
if __name__ == "__main__":
    print("=" * 60)
    print("PROGRAM ANN UNTUK KLASIFIKASI")
    print("=" * 60)
    print()
    
    # Contoh dataset sederhana (mirip Iris dataset)
    # 4 fitur: panjang sepal, lebar sepal, panjang petal, lebar petal
    # 3 kelas: Setosa (0), Versicolor (1), Virginica (2)
    
    np.random.seed(42)
    
    # Generate data sintetis
    # Kelas 0
    X_class0 = np.random.randn(40, 4) * 0.5 + np.array([5.0, 3.5, 1.5, 0.3])
    y_class0 = np.zeros((40, 1))
    
    # Kelas 1
    X_class1 = np.random.randn(40, 4) * 0.5 + np.array([6.0, 2.8, 4.5, 1.3])
    y_class1 = np.ones((40, 1))
    
    # Kelas 2
    X_class2 = np.random.randn(40, 4) * 0.5 + np.array([6.5, 3.0, 5.5, 2.0])
    y_class2 = np.ones((40, 1)) * 2
    
    # Gabungkan data
    X = np.vstack([X_class0, X_class1, X_class2])
    y_labels = np.vstack([y_class0, y_class1, y_class2]).flatten()
    
    # Normalisasi data
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    
    # One-hot encoding untuk y
    y = np.zeros((len(y_labels), 3))
    for i, label in enumerate(y_labels):
        y[i, int(label)] = 1
    
    print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features, {y.shape[1]} classes")
    print()
    
    # Split data (80% train, 20% test)
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    y_test_labels = y_labels[split_idx:]
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    print()
    
    # Buat dan latih neural network
    # Arsitektur: 4 input -> 8 hidden -> 3 output
    ann = SimpleANN(layers=[4, 8, 3], learning_rate=0.1)
    
    print("Training Neural Network...")
    print("-" * 60)
    ann.train(X_train, y_train, epochs=1000, batch_size=16, verbose=True)
    
    print()
    print("=" * 60)
    print("EVALUASI MODEL")
    print("=" * 60)
    
    # Test accuracy
    predictions = ann.predict(X_test)
    test_accuracy = np.mean(predictions == y_test_labels) * 100
    
    print(f"\nTest Accuracy: {test_accuracy:.2f}%")
    print()
    
    # Tampilkan beberapa prediksi
    print("Contoh Prediksi:")
    print("Actual | Predicted")
    print("-" * 30)
    for i in range(min(10, len(X_test))):
        print(f"  {int(y_test_labels[i])}    |     {predictions[i]}")
    
    print()
    print("Keterangan kelas:")
    print("0 = Setosa")
    print("1 = Versicolor")
    print("2 = Virginica")
