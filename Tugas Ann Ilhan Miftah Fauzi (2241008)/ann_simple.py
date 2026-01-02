"""
Program Sederhana Artificial Neural Network (ANN)
Implementasi feedforward neural network dengan backpropagation
"""

import numpy as np
import matplotlib.pyplot as plt


class NeuralNetwork:
    """
    Kelas untuk membuat dan melatih neural network sederhana
    """
    
    def __init__(self, input_size, hidden_size, output_size, learning_rate=0.1):
        """
        Inisialisasi Neural Network
        
        Parameters:
        - input_size: jumlah neuron di input layer
        - hidden_size: jumlah neuron di hidden layer
        - output_size: jumlah neuron di output layer
        - learning_rate: learning rate untuk training
        """
        self.learning_rate = learning_rate
        
        # Inisialisasi weights secara random
        self.weights_input_hidden = np.random.randn(input_size, hidden_size) * 0.5
        self.bias_hidden = np.zeros((1, hidden_size))
        
        self.weights_hidden_output = np.random.randn(hidden_size, output_size) * 0.5
        self.bias_output = np.zeros((1, output_size))
        
        # Untuk menyimpan history loss
        self.loss_history = []
    
    def sigmoid(self, x):
        """Fungsi aktivasi sigmoid"""
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def sigmoid_derivative(self, x):
        """Turunan fungsi sigmoid"""
        return x * (1 - x)
    
    def forward(self, X):
        """
        Forward propagation
        
        Parameters:
        - X: input data
        
        Returns:
        - output: hasil prediksi
        """
        # Input ke hidden layer
        self.hidden_input = np.dot(X, self.weights_input_hidden) + self.bias_hidden
        self.hidden_output = self.sigmoid(self.hidden_input)
        
        # Hidden ke output layer
        self.final_input = np.dot(self.hidden_output, self.weights_hidden_output) + self.bias_output
        self.final_output = self.sigmoid(self.final_input)
        
        return self.final_output
    
    def backward(self, X, y, output):
        """
        Backward propagation (backpropagation)
        
        Parameters:
        - X: input data
        - y: target output
        - output: hasil prediksi dari forward propagation
        """
        # Hitung error
        output_error = y - output
        output_delta = output_error * self.sigmoid_derivative(output)
        
        # Hitung error di hidden layer
        hidden_error = output_delta.dot(self.weights_hidden_output.T)
        hidden_delta = hidden_error * self.sigmoid_derivative(self.hidden_output)
        
        # Update weights dan bias
        self.weights_hidden_output += self.hidden_output.T.dot(output_delta) * self.learning_rate
        self.bias_output += np.sum(output_delta, axis=0, keepdims=True) * self.learning_rate
        
        self.weights_input_hidden += X.T.dot(hidden_delta) * self.learning_rate
        self.bias_hidden += np.sum(hidden_delta, axis=0, keepdims=True) * self.learning_rate
    
    def train(self, X, y, epochs=10000, verbose=True):
        """
        Melatih neural network
        
        Parameters:
        - X: input data
        - y: target output
        - epochs: jumlah iterasi training
        - verbose: tampilkan progress training
        """
        for epoch in range(epochs):
            # Forward propagation
            output = self.forward(X)
            
            # Backward propagation
            self.backward(X, y, output)
            
            # Hitung loss (Mean Squared Error)
            loss = np.mean((y - output) ** 2)
            self.loss_history.append(loss)
            
            # Tampilkan progress
            if verbose and (epoch % 1000 == 0 or epoch == epochs - 1):
                print(f"Epoch {epoch}/{epochs} - Loss: {loss:.6f}")
    
    def predict(self, X):
        """
        Melakukan prediksi
        
        Parameters:
        - X: input data
        
        Returns:
        - prediction: hasil prediksi
        """
        return self.forward(X)
    
    def plot_loss(self):
        """Menampilkan grafik loss selama training"""
        plt.figure(figsize=(10, 6))
        plt.plot(self.loss_history)
        plt.xlabel('Epoch')
        plt.ylabel('Loss (MSE)')
        plt.title('Training Loss over Time')
        plt.grid(True)
        plt.show()


# Contoh penggunaan: Problem XOR
if __name__ == "__main__":
    print("=" * 60)
    print("PROGRAM ARTIFICIAL NEURAL NETWORK SEDERHANA")
    print("=" * 60)
    print()
    
    # Dataset XOR (problem klasik untuk neural network)
    print("Contoh 1: XOR Problem")
    print("-" * 60)
    
    # Input (XOR truth table)
    X = np.array([
        [0, 0],
        [0, 1],
        [1, 0],
        [1, 1]
    ])
    
    # Output yang diharapkan
    y = np.array([
        [0],
        [1],
        [1],
        [0]
    ])
    
    print("Data Training (XOR):")
    print("Input | Output")
    print("-" * 20)
    for i in range(len(X)):
        print(f"{X[i]} | {y[i][0]}")
    print()
    
    # Buat neural network
    # 2 input neurons, 4 hidden neurons, 1 output neuron
    nn = NeuralNetwork(input_size=2, hidden_size=4, output_size=1, learning_rate=0.5)
    
    print("Training Neural Network...")
    print()
    
    # Training
    nn.train(X, y, epochs=10000, verbose=True)
    
    print()
    print("=" * 60)
    print("HASIL PREDIKSI SETELAH TRAINING")
    print("=" * 60)
    
    # Testing
    predictions = nn.predict(X)
    
    print("Input | Target | Prediksi | Rounded")
    print("-" * 50)
    for i in range(len(X)):
        pred = predictions[i][0]
        rounded = 1 if pred > 0.5 else 0
        print(f"{X[i]} | {y[i][0]:.0f}      | {pred:.6f} | {rounded}")
    
    print()
    print("Training selesai!")
    
    # Uncomment untuk melihat grafik loss
    # nn.plot_loss()
