import streamlit as st
import torch
from transformers import AutoModel, BertTokenizerFast
import torch.nn as nn
import pickle

with open('label_encoder.pkl', 'rb') as file:
    label_encoder = pickle.load(file)

labels = label_encoder.classes_
bert = AutoModel.from_pretrained('bert-base-uncased')
tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
for param in bert.parameters():
    param.requires_grad = False
class BERT_Arch(nn.Module):

    def __init__(self, bert):
      
      super(BERT_Arch, self).__init__()

      self.bert = bert 
      
      # dropout layer
      self.dropout = nn.Dropout(0.1)
      
      # relu activation function
      self.relu =  nn.ReLU()

      # dense layer 1
      self.fc1 = nn.Linear(768,512)
      
      # dense layer 2 (Output layer)
      self.fc2 = nn.Linear(512,22)

      #softmax activation function
      self.softmax = nn.LogSoftmax(dim=1)

    #define the forward pass
    def forward(self, sent_id, mask):

      #pass the inputs to the model  
      _, cls_hs = self.bert(sent_id, attention_mask=mask, return_dict=False)
      
      x = self.fc1(cls_hs)

      x = self.relu(x)

      x = self.dropout(x)

      # output layer
      x = self.fc2(x)
      
      # apply softmax activation
      x = self.softmax(x)

      return x

# Function to load the saved model weights
def load_model(model_path, model, device):
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.to(device)
    model.eval()  # Set model to evaluation mode
    return model

# Function to perform prediction on input text
def predict(model, text_input, device):
    # Tokenize the input text
    encoding = tokenizer(
        text_input,
        padding=True,
        truncation=True,
        return_tensors='pt',
        max_length=512
    )
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)
    
    # Make prediction (disable gradient computation for inference)
    with torch.no_grad():
        outputs = model(input_ids, attention_mask)
        preds = torch.argmax(outputs, dim=1)
    return preds.item()  # Return the predicted class index

# Define device (GPU if available, otherwise CPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load the model
model_path = "model_weights.pth"
num_labels = len(labels)
bert = AutoModel.from_pretrained('bert-base-uncased')
model = BERT_Arch(bert)
model = load_model(model_path, model, device)

# Streamlit application interface
st.title("BERT Text Classifier")
st.write("Enter the values for each feature to construct the input text and predict the class.")

# User inputs
N = st.number_input("N", value=0.0)
P = st.number_input("P", value=0.0)
K = st.number_input("K", value=0.0)
temperature = st.number_input("Temperature", value=0.0)
humidity = st.number_input("Humidity", value=0.0)
ph = st.number_input("pH", value=7.0)
rainfall = st.number_input("Rainfall", value=0.0)
soil_type = st.text_input("Soil Type", value="clay")

# Create input text in the same format as used during training
input_text = (
    f"N is {N}, P is {P}, K is {K}, temperature is {temperature}, "
    f"humidity is {humidity}, ph is {ph}, rainfall is {rainfall}, soil_type is {soil_type}"
)



# Predict when the user clicks the button
if st.button("Predict"):
    st.write("Constructed input text:")
    st.code(input_text)
    pred_class_index = predict(model, input_text, device)
    pred_class_label = labels[pred_class_index]
    st.success(f"Predicted class index: {pred_class_index}")
    st.success(f"Predicted class label: {pred_class_label}")
