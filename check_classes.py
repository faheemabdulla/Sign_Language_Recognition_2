import pickle

# Load the label encoder
with open('label_encoder.pickle', 'rb') as f:
    label_encoder = pickle.load(f)

# Print all the classes the model knows
print("The model knows these classes:")
print(label_encoder.classes_)