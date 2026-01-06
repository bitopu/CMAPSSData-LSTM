#Reat RUL data train_FD0002
import numpy as np
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import os
def read_rul_data(file_path):
    rul_data = np.loadtxt(file_path, dtype=np.float32)
    return rul_data
def normalize_features(rul_data):
    features = rul_data[:, 2:]
    mean = np.mean(features, axis=0)
    std = np.std(features, axis=0)
    normalized_features = (features - mean) / std
    rul_data_normalized = np.hstack((rul_data[:, :2], normalized_features))
    return rul_data_normalized, mean, std

#Extract RUL values from last row of each engine's data
def extract_rul_values(rul_data):
    engine_ids = np.unique(rul_data[:, 0])
    rul_values = {}
    for engine_id in engine_ids:
        engine_data = rul_data[rul_data[:, 0] == engine_id]
        total_cycles = engine_data.shape[0]
        rul_values[int(engine_id)] = total_cycles
    return rul_values

def add_rul_column(rul_data, rul_values):
    rul_column = []
    for row in rul_data:
        engine_id = int(row[0])
        current_cycle = int(row[1])
        total_cycles = rul_values[engine_id]
        rul = total_cycles - current_cycle
        rul = min(rul, 100)  # Clip RUL at 100
        rul_column.append(rul)
    rul_column = np.array(rul_column).reshape(-1, 1)
    rul_data_with_rul = np.hstack((rul_data, rul_column))
    return rul_data_with_rul
def build_window_sequences(rul_data_with_rul, window_size):
    sequences = []
    rul_values = []
    engine_ids = np.unique(rul_data_with_rul[:, 0])
    for engine_id in engine_ids:
        engine_data = rul_data_with_rul[rul_data_with_rul[:, 0] == engine_id]
        num_cycles = engine_data.shape[0]
        for start_idx in range(num_cycles - window_size + 1):
            end_idx = start_idx + window_size
            window = engine_data[start_idx:end_idx, 2:-1]  # Exclude Engine ID, Cycle, and RUL columns
            rul = engine_data[end_idx - 1, -1]  # RUL at the end of the window
            sequences.append(window)
            rul_values.append(rul)
    return np.array(sequences), np.array(rul_values)





import torch
import torch.nn as nn
import torch
import torch.nn as nn
import math

class ScaledDotProductAttention(nn.Module):
    def __init__(self, input_dim, d_k):
        super(ScaledDotProductAttention, self).__init__()
        self.d_k = d_k
        
        # Linear projections for Q, K, V
        # "Q = self.input(I), K = self.input(I), V = self.input(I)"
        # We use 3 separate layers to allow the model to learn different representations for each.
        self.W_q = nn.Linear(input_dim, d_k)
        self.W_k = nn.Linear(input_dim, d_k)
        self.W_v = nn.Linear(input_dim, d_k)
        
    def forward(self, x):
        # x shape: (Batch, Window, input_dim) (This is the LSTM output)
        batch_size = x.size(0)
        
        # 1. Project input to Q, K, V
        Q = self.W_q(x)  # (Batch, Window, d_k)
        K = self.W_k(x)  # (Batch, Window, d_k)
        V = self.W_v(x)  # (Batch, Window, d_k)
        
        # 2. Calculate Attention Scores (Eq. 6 inside Softmax)
        # We transpose K to (Batch, d_k, Window) to allow matrix multiplication
        # (Batch, Window, d_k) x (Batch, d_k, Window) -> (Batch, Window, Window)
        scores = torch.bmm(Q, K.transpose(1, 2)) / math.sqrt(self.d_k)
        
        # 3. Apply Softmax to get the Attention Matrix (Eq. 6)
        attention_map = torch.softmax(scores, dim=-1) # (Batch, Window, Window)
        
        # 4. Multiply by V (Eq. 7)
        # (Batch, Window, Window) x (Batch, Window, d_k) -> (Batch, Window, d_k)
        context = torch.bmm(attention_map, V)
        
        return context
class CNN_LSTM_Attention_Softmax(nn.Module):
    def __init__(self, window_size, num_features, lstm_hidden_size=64, attention_head_size=32):
        super(CNN_LSTM_Attention_Softmax, self).__init__()
        self.window_size = window_size
        self.num_features = num_features
        self.feature_h = 24
        self.feature_w = 1
        
        # --- CNN Part (Same as before) ---
        self.conv1 = nn.Conv2d(1, 36, kernel_size=(3, 1), stride=1, padding=(1, 0))
        self.pool = nn.MaxPool2d(kernel_size=(3, 1), stride=1)
        self.dropout = nn.Dropout(p=0.2)
        
        # Calculate LSTM input size automatically
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.feature_h, self.feature_w)
            dummy = self.pool(torch.relu(self.conv1(dummy)))
            self.cnn_output_flat_size = dummy.view(1, -1).size(1)

        # --- LSTM Part ---
        self.lstm = nn.LSTM(input_size=self.cnn_output_flat_size, 
                            hidden_size=lstm_hidden_size, 
                            num_layers=1, 
                            batch_first=True)

        # --- Self-Attention Part (New) ---
        # Input to attention is LSTM hidden size
        # d_k is the size of the attention vector (e.g., 32)
        self.self_attention = ScaledDotProductAttention(input_dim=lstm_hidden_size, d_k=attention_head_size)

        # --- Output Part ---
        # The output of attention is (Batch, Window, d_k)
        # We flatten this to (Batch, Window * d_k)
        self.fc = nn.Linear(window_size * attention_head_size, 1)

    def forward(self, x):
        batch_size = x.size(0)
        
        # 1. CNN
        x = x.view(batch_size * self.window_size, 1, self.feature_h, self.feature_w)
        x = self.pool(torch.relu(self.conv1(x)))
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = x.view(batch_size, self.window_size, -1)
        
        # 2. LSTM
        lstm_out, _ = self.lstm(x) 
        # Shape: (Batch, Window, lstm_hidden_size)

        # 3. Self-Attention (Eq 6 & 7)
        # Q, K, V are all derived from lstm_out inside this block
        attn_out = self.self_attention(lstm_out)
        # Shape: (Batch, Window, attention_head_size)

        # 4. Flatten & Predict
        flattened = attn_out.view(batch_size, -1)
        output = self.fc(flattened)
        
        return output
class OverEstimationPenaltyLoss(nn.Module):
    def __init__(self, penalty_weight=1.0):
        super(OverEstimationPenaltyLoss, self).__init__()
        self.penalty_weight = penalty_weight

    def forward(self, predictions, targets):
        loss = nn.MSELoss()(predictions, targets)
        overestimation = torch.clamp(predictions - targets, min=0)
        penalty = self.penalty_weight * torch.mean(overestimation ** 2)
        return loss + penalty
window_size = 40
rul_data = read_rul_data('train_FD002.txt')
rul_data, mean, std = normalize_features(rul_data)
rul_values = extract_rul_values(rul_data)
rul_data_with_rul = add_rul_column(rul_data, rul_values)
num_features = rul_data_with_rul.shape[1] - 3  # Exclude Engine ID, Cycle, and RUL columns
model = CNN_LSTM_Attention_Softmax(window_size, num_features)

checkpoint = 'cnn_lstm_attention_softmax_model.pth'
if os.path.exists(checkpoint):
    model.load_state_dict(torch.load(checkpoint, map_location='cpu'))
    print('Loaded trained Model.')
else:
    print("Model not found. Training new model...")
    ax = plt.subplot()
    ax.plot(rul_data_with_rul[:, -1])
    ax.set_xlabel('Cycle')
    ax.set_ylabel('RUL')
    plt.show()
    sequences, rul_values = build_window_sequences(rul_data_with_rul, window_size)
    print(sequences.shape)
    print(rul_values.shape)
    rul_values = rul_values / 100.0
    train_size = int(0.8 * len(sequences))
    train_sequences = sequences[:train_size]
    train_rul_values = rul_values[:train_size]
    val_sequences = sequences[train_size:]
    val_rul_values = rul_values[train_size:]
    criterion = OverEstimationPenaltyLoss(penalty_weight=1.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)
    sequences_tensor = torch.tensor(train_sequences, dtype=torch.float32)
    rul_values_tensor = torch.tensor(train_rul_values, dtype=torch.float32).unsqueeze(-1)
    num_epochs = 30
    batch_size = 64
    for epoch in range(num_epochs):
        model.train()
        permutation = torch.randperm(sequences_tensor.size(0))
        for i in range(0, sequences_tensor.size(0), batch_size):
            indices = permutation[i:i + batch_size]
            batch_sequences = sequences_tensor[indices]
            batch_rul_values = rul_values_tensor[indices]
            optimizer.zero_grad()
            outputs = model(batch_sequences)
            loss = criterion(outputs, batch_rul_values)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_sequences_tensor = torch.tensor(val_sequences, dtype=torch.float32)
            val_rul_values_tensor = torch.tensor(val_rul_values, dtype=torch.float32).unsqueeze(-1)
            val_outputs = model(val_sequences_tensor)
            val_loss = criterion(val_outputs, val_rul_values_tensor)
        print(f'Epoch {epoch+1}/{num_epochs}, Training Loss: {loss.item()}, Validation Loss: {val_loss.item()}')
    print("Training completed.")
    torch.save(model.state_dict(), checkpoint)
    print('Saved trained Model.')

# Plot results for engine 1
model.eval()
# with torch.no_grad():
#     engine_id = 2
#     engine_data = rul_data_with_rul[rul_data_with_rul[:, 0] == engine_id]
#     num_cycles = engine_data.shape[0]
#     engine_sequences = []
#     for start_idx in range(num_cycles - window_size + 1):
#         end_idx = start_idx + window_size
#         window = engine_data[start_idx:end_idx, 2:-1]  # Exclude Engine ID, Cycle, and RUL columns
#         engine_sequences.append(window)
#     engine_sequences = np.array(engine_sequences)
#     engine_sequences_tensor = torch.tensor(engine_sequences, dtype=torch.float32)
#     predicted_rul = model(engine_sequences_tensor).numpy().squeeze()
#     actual_rul = engine_data[window_size - 1:, -1]
#     plt.plot(predicted_rul*100, label='Predicted RUL')
#     plt.plot(actual_rul, label='Actual RUL')
#     plt.xlabel('Cycle')
#     plt.ylabel('RUL')
#     plt.title(f'Engine {engine_id} RUL Prediction')
#     plt.legend()
#     plt.show()


# Plot results for engine 2
engine_id = 44
def plot_engine_rul_prediction(engine_id):
    model.eval()
    with torch.no_grad():
        engine_data = rul_data_with_rul[rul_data_with_rul[:, 0] == engine_id]
        num_cycles = engine_data.shape[0]
        engine_sequences = []
        for start_idx in range(num_cycles - window_size + 1):
            end_idx = start_idx + window_size
            window = engine_data[start_idx:end_idx, 2:-1]  # Exclude Engine ID, Cycle, and RUL columns
            engine_sequences.append(window)
        engine_sequences = np.array(engine_sequences)
        engine_sequences_tensor = torch.tensor(engine_sequences, dtype=torch.float32)
        predicted_rul = model(engine_sequences_tensor).numpy().squeeze()
        actual_rul = engine_data[window_size - 1:, -1]
        plt.plot(predicted_rul*100, label='Tuổi thọ (RUL) dự đoán')
        plt.plot(actual_rul, label='Tuổi thọ (RUL) thực tế')
        plt.xlabel('Chu kỳ')
        plt.ylabel('Tuổi thọ (RUL)')
        plt.title(f'Tuổi thọ còn lại động cơ số {engine_id}')
        plt.legend()
        plt.grid(True,'both','both')
        plt.show()
        
# plot_engine_rul_prediction(engine_id)
# engine_ids = np.unique(rul_data[:, 0].astype(int))
# plot_engine_id = np.random.randint(1, len(engine_ids)+1, 4)
# for i, engine_id in enumerate(plot_engine_id):
#     plot_engine_rul_prediction(engine_id)
test_data = read_rul_data('test_FD002.txt')
engine_ids_test = np.unique(test_data[:, 0].astype(int))
ax = plt.subplot()
#plot number of cycles for each engine in test data
engine_cycles = [test_data[test_data[:,0]==engine_id].shape[0] for engine_id in engine_ids_test]
ax.bar(engine_ids_test, engine_cycles)
#plot point of eninges that have at least window_size cycles
ax.hlines(y=window_size,xmin=0, xmax=len(engine_ids_test)-1, color='g', linestyle='--', label='Ngưỡng dữ liệu cần thiết')
plt.title('Số chu kỳ hoạt động của từng động cơ')
plt.ylabel('Độ dài chu kỳ')
plt.xlabel('Mã số động cơ')
plt.grid(True,'both','both')
# circle top of bars that have less than window_size cycles
red_star_label_added = False
for i, engine_id in enumerate(engine_ids_test):
    if engine_cycles[i]<window_size:
        ax.plot(engine_id, engine_cycles[i], 'r*', markersize=5, label='Động cơ có dữ liệu không đủ' if not red_star_label_added else "")
        red_star_label_added = True
# add legend to explain the red star
ax.legend()

plt.show()

engine_ids_window = engine_ids_test[[test_data[test_data[:,0]==engine_id].shape[0]>=window_size for engine_id in engine_ids_test]]
print(f'Number of engines in test data: {len(engine_ids_test)}')
print(f'Number of engines with at least {window_size} cycles: {len(engine_ids_window)}')
#extract last window_size cycles for each engine
test_sequences = []
for engine_id in engine_ids_window:
    engine_data = test_data[test_data[:,0]==engine_id]
    engine_data_normalized = (engine_data[:,2:]-mean)/std
    if engine_data_normalized.shape[0]>=window_size:
        last_window = engine_data_normalized[-window_size:None:]
        test_sequences.append(last_window)
test_sequences = np.array(test_sequences)
test_sequences_tensor = torch.tensor(test_sequences, dtype=torch.float32)
with torch.no_grad():
    test_predictions = model(test_sequences_tensor).numpy().squeeze()
    test_predictions = test_predictions*100
test_actual = np.loadtxt('RUL_FD002.txt', dtype=np.float32)
test_actual = test_actual[[int(engine_id) -1 for engine_id in engine_ids_window],]
test_actual.clip(max=100, out=test_actual)
# calculate RMSE
rmse = np.sqrt(mean_squared_error(test_actual, test_predictions))
print(f'Test RMSE: {rmse:.2f}')
# calculate MAPE
mape = np.mean(np.abs(test_predictions-test_actual)/test_actual)
ax = plt.subplot()
ax.plot(test_actual, label='Tuổi thọ (RUL) thực tế')
ax.plot(test_predictions, label='Tuổi thọ (RUL) dự đoán')
ax.set_xlabel('Mã số động cơ')
ax.set_ylabel('Tuổi thọ (RUL)')
ax.set_title(f'RMSE: {rmse:.2f}, MAPE: {mape*100:.2f}%')
ax.legend()
plt.grid(True,'both','both')
plt.show()
