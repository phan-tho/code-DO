"""Train the fresh MNIST encoder for the signal-rotation experiment."""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mnist_features import DEFAULT_RAW, BATCH_SIZE, LEARNING_RATE, make_splits, pixels, read_idx

SEED = 84617
EPOCHS = 16


def network():
    return nn.Sequential(nn.Linear(784, 96), nn.ReLU(), nn.Linear(96, 32),
                         nn.ReLU(), nn.Linear(32, 10))


def forward_features(model, input_images):
    with torch.no_grad():
        trunk = model[:-1]
        return torch.cat([trunk(chunk) for chunk in pixels(input_images).split(512)]).numpy()


def main():
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    images, image_hash = read_idx(DEFAULT_RAW / 'train-images-idx3-ubyte', 2051, 3)
    labels, label_hash = read_idx(DEFAULT_RAW / 'train-labels-idx1-ubyte', 2049, 1)
    splits = make_splits(labels)
    x, y = pixels(images), torch.from_numpy(labels).long()
    train_ids = torch.from_numpy(splits['pretrain_idx'])
    model = network()
    generator = torch.Generator().manual_seed(SEED + 5)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    history = []
    for epoch in range(EPOCHS):
        loss_sum = 0.
        order = train_ids[torch.randperm(len(train_ids), generator=generator)]
        for batch in order.split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x[batch]), y[batch])
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch)
        history.append(loss_sum / len(order))
    model.eval()
    torch.save(model.state_dict(), HERE / 'mnist_rotation_encoder.pt')
    h = forward_features(model, images)
    np.savez_compressed(HERE / 'mnist_rotation_train.npz', h=h, **splits)
    metadata = {'seed': SEED, 'epochs': EPOCHS, 'architecture': '784-96-ReLU-32-ReLU-10',
                'optimizer': 'Adam', 'learning_rate': LEARNING_RATE, 'batch': BATCH_SIZE,
                'training_loss': history, 'input_hashes': [image_hash, label_hash],
                'split': 'Same stratified pretraining/calibration/validation/head pool as original pilot. New initialization and order.'}
    (HERE / 'mnist_rotation_encoder.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('Encoder trained. Final training cross-entropy', history[-1])


if __name__ == '__main__':
    main()
