import torch
import torch.nn as nn
from torchvision import models
from tqdm import tqdm
import copy


def make_model(num_classes, pretrained = True):
    """loads ImageNet-pretrained ResNet-18 and swaps the last layer to output num_classes scores"""
    """take in batch of images, output batch number of rows and 8 columns --> each row holds one image's 8 scores --> highest is the prediction"""

    #pretrained --> loads weights pretrained on imgs --> gives basically head start to detecting edges textures shape --> summarize as numbers that capture key things abt img
    #not pretrained --> for project.ipynb --> will use weights from trained checkpoint in models dir
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    #reads 512 numbers from the img and decides which class it is
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def train_one_epoch(model, loader, loss_fn, optimizer, device):
    """one pass over training data, updates weights, returns avg loss and accuracy"""
    model.train()
    total_loss, correct, count = 0.0, 0, 0
    bar = tqdm(loader, unit="batch", leave=False)
    for x, y in bar:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = loss_fn(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y)
        correct += (out.argmax(dim=1) == y).sum().item()
        count += len(y)
    return total_loss / count, correct / count

def evaluate(model, loader, loss_fn, device):
    """one pass over validation data with no weight updates, returns avg loss and accuracy"""
    model.eval()
    total_loss, correct, count = 0.0, 0, 0
    with torch.no_grad():
        for x, y in tqdm(loader, unit="batch", leave = True):
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            total_loss += loss.item() * len(y)
            correct += (out.argmax(dim=1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count

@torch.no_grad()
def get_outputs(model, loader, device):
    """returns probabilities, 512-d embeddings, and labels for every image in loader"""
    
    """probs --> how likely the model thinks each image belongs to that class --> each row adds up to 1"""
    """8 columns, rows = num of images --> all_probs has shape [7180, 8]"""

    """emb --> each row is an image, 512 columns for the features the network learned to detect --> all_emb[7180, 512] --> 512 bc the last block of network produces 512 feature channels"""
    """similar tissues get similar rows"""
    """use for distance score --> basically each row is a point in a 512-dim space, and the same tissue types imgs form clusters"""

    
    """labels --> one number per image (true answer, 0-7 for known classes in order of known list 0=ADI, 1=BACK... and -1 for unknown)"""
    model.eval()
    body = copy.deepcopy(model)
    body.fc = torch.nn.Identity()
    all_probs, all_emb, all_labels = [], [], []
    for x, y in tqdm(loader, unit="batch", leave = True):
        emb = body(x.to(device))
        probs = torch.softmax(model.fc(emb), dim=1)
        all_probs.append(probs.cpu())
        all_emb.append(emb.cpu())
        all_labels.append(y)
    return torch.cat(all_probs), torch.cat(all_emb), torch.cat(all_labels)