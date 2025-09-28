import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# --- 1. Load the MNIST Dataset ---
# The MNIST dataset is included in Keras, so we can load it directly.
# It's already split into a training set and a testing set.
mnist = tf.keras.datasets.mnist
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# --- 2. Preprocess the Data ---
# The images are 28x28 pixel grids with values from 0 to 255.
# We "normalize" them by dividing by 255 so all values are between 0 and 1.
# Neural networks work better with normalized data.
x_train, x_test = x_train / 255.0, x_test / 255.0

# --- 3. Build the Neural Network Model ---
# We'll create a simple sequential model, which is a stack of layers.
model = tf.keras.models.Sequential([
    # This layer flattens the 28x28 image into a single 784-pixel line.
    tf.keras.layers.Flatten(input_shape=(28, 28)),
    
    # This is a "Dense" layer with 128 neurons. It's a standard hidden layer.
    # The 'relu' activation function helps the network learn complex patterns.
    tf.keras.layers.Dense(128, activation='relu'),
    
    # This is the output layer. It has 10 neurons, one for each digit (0-9).
    # The 'softmax' activation turns the output into probabilities for each class.
    tf.keras.layers.Dense(10, activation='softmax')
])

# --- 4. Compile the Model ---
# Before training, we configure the model's learning process.
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# --- 5. Train the Model ---
# We "fit" the model to the training data. An "epoch" is one full pass
# over the entire training dataset. We'll do 5 passes.
print("--- STARTING TRAINING ---")
model.fit(x_train, y_train, epochs=5)
print("--- TRAINING FINISHED ---")

# --- 6. Evaluate the Model ---
# Now, we test the model's performance on the "test" dataset, which
# it has never seen before. This gives us a true measure of its accuracy.
print("\n--- EVALUATING ON TEST DATA ---")
loss, accuracy = model.evaluate(x_test, y_test, verbose=2)
print(f"\nTest Accuracy: {accuracy:.4f}")

# --- 7. Make Predictions and Visualize Results ---
# Let's predict the first 10 images from the test set and see how we did.
print("\n--- VISUALIZING PREDICTIONS ---")
predictions = model.predict(x_test)

for i in range(10):
    # Create a subplot for each image
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i], cmap=plt.cm.binary) # Display the image in black & white
    plt.xticks([]) # Remove x-axis ticks
    plt.yticks([]) # Remove y-axis ticks
    
    # Get the predicted digit (the one with the highest probability)
    predicted_label = np.argmax(predictions[i])
    true_label = y_test[i]
    
    # Set the color to green for correct predictions, red for incorrect
    color = 'green' if predicted_label == true_label else 'red'
    
    # Set the title of the image
    plt.xlabel(f"Pred: {predicted_label} | True: {true_label}", color=color)

# Show the plot with all 10 images
plt.tight_layout()
plt.show()