import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import torchvision.models as models


class DynamicWidthModel(nn.Module):
    """Common, auditable interface for nested-prefix dynamic-width models."""

    dynamic_width_supported = True

    @staticmethod
    def _width(size, p):
        if not 0 < float(p) <= 1:
            raise ValueError(f"dynamic model width p must lie in (0, 1], got {p}")
        return max(1, min(size, int(size * float(p))))

    def _full_coverage(self):
        return {
            key: torch.ones_like(value, dtype=torch.bool, device=value.device)
            for key, value in self.state_dict(keep_vars=True).items()
            if torch.is_floating_point(value)
        }

    @staticmethod
    def _prefix(mask, dimensions):
        slices = tuple(slice(0, dimensions.get(index, size)) for index, size in enumerate(mask.shape))
        mask[slices] = True


class LinearLayer(nn.Module):
    def __init__(self, input_dimension, num_classes, bias=True):
        super(LinearLayer, self).__init__()
        self.input_dimension = input_dimension
        self.num_classes = num_classes
        self.fc = nn.Linear(input_dimension, num_classes, bias=bias)

    def forward(self, x):
        return self.fc(x)


class MedMnistBase(nn.Module):
    def __init__(self, in_channels, num_classes):
        super(MedMnistBase, self).__init__()

        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3),
            nn.BatchNorm2d(16),
            nn.ReLU())

        self.layer2 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.layer3 = nn.Sequential(
            nn.Conv2d(16, 64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU())

        self.layer4 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU())

        self.layer5 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))

        self.fc = nn.Sequential(
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes))

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

class FemnistCNN(nn.Module):
    """
    Implements a model with two convolutional layers followed by pooling, and a final dense layer with 2048 units.
    Same architecture used for FEMNIST in "LEAF: A Benchmark for Federated Settings"__
    We use `zero`-padding instead of  `same`-padding used in
     https://github.com/TalwalkarLab/leaf/blob/master/models/femnist/cnn.py.
    """

    def __init__(self, num_classes):
        super(FemnistCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 32, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, 5)

        self.fc1 = nn.Linear(64 * 4 * 4, 2048)
        self.output = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 4 * 4)
        x = F.relu(self.fc1(x))
        x = self.output(x)
        return x


class FjordFemnistCNN(DynamicWidthModel):
    """
        Implements a model with two convolutional layers followed by pooling, and a final dense layer with 10 units.
    """

    def __init__(self, num_classes):
        super(FjordFemnistCNN, self).__init__()
        self.p = 1
        self.conv1 = nn.Conv2d(1, 10, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(10, 20, 5)
        self.fc1 = nn.Linear(980, num_classes)

    def coverage_masks(self, p=None):
        p = self.p if p is None else float(p)
        c1 = self._width(self.conv1.out_channels, p)
        c2 = self._width(self.conv2.out_channels, p)
        features = c2 * 7 * 7
        masks = {key: torch.zeros_like(value, dtype=torch.bool) for key, value in self._full_coverage().items()}
        self._prefix(masks["conv1.weight"], {0: c1})
        self._prefix(masks["conv1.bias"], {0: c1})
        self._prefix(masks["conv2.weight"], {0: c2, 1: c1})
        self._prefix(masks["conv2.bias"], {0: c2})
        self._prefix(masks["fc1.weight"], {1: features})
        masks["fc1.bias"].fill_(True)
        return masks

    def forward(self, x, p=1):
        self.p = float(p)
        c1 = self._width(self.conv1.out_channels, self.p)
        c2 = self._width(self.conv2.out_channels, self.p)
        x = F.conv2d(
            x,
            self.conv1.weight[:c1],
            self.conv1.bias[:c1],
            1,  # stride
            2  # padding
        )
        x = self.pool(F.relu(x))
        # Second conv
        x = F.conv2d(
            x,
            self.conv2.weight[:c2, :c1],
            self.conv2.bias[:c2],
            1,  # stride
            2  # padding
        )
        x = self.pool(F.relu(x))
        x = x.view(x.size(0), -1)
        x = F.linear(x, self.fc1.weight[:, :c2 * 7 * 7], self.fc1.bias)
        return x


class FjordCNNCifar10(nn.Module):

    def __init__(self, num_classes):
        super(FjordCNNCifar10, self).__init__()
        self.p = 1
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    # def set_p(self , p):
    #    self.p = p
    def _masked(self, param, prev_param=None, dim=0):
        if dim == 0:
            _param = param[param.mask]
        else:
            _param = param[:, param.mask]
        if prev_param is not None:
            _param = _param[:, prev_param.mask]
        return _param

    def _get_mask(self, layer, dim=0, dropout_rate=1):
        N = layer.shape[dim]
        mask = np.zeros(N).astype(bool)
        mask[:int(N * dropout_rate)] = True
        return mask

    def compute_masks(self):
        self.conv1.weight.mask = self._get_mask(self.conv1.weight, dropout_rate=self.p)
        self.conv1.bias.mask = self._get_mask(self.conv1.bias, dropout_rate=self.p)

        self.conv2.weight.mask = self._get_mask(self.conv2.weight, dropout_rate=self.p)
        self.conv2.weight.prev_mask = self.conv1.weight.mask
        self.conv2.bias.mask = self._get_mask(self.conv2.bias, dropout_rate=self.p)

        self.fc1.weight.mask = self._get_mask(self.fc1.weight, dim=1, dropout_rate=self.p)
        # self.fc1.bias.mask = self._get_mask(self.fc1.bias, dim=1, dropout_rate=self.p)
        self.fc2.weight.mask = self._get_mask(self.fc2.weight, dim=1, dropout_rate=self.p)
        # self.fc2.bias.mask = self._get_mask(self.fc2.bias, dim=1, dropout_rate=self.p)
        self.fc3.weight.mask = self._get_mask(self.fc3.weight, dim=1, dropout_rate=self.p)
        # self.output.weight.mask = self._get_mask(self.output.weight, dim=1, dropout_rate=self.p)

    def forward(self, x, p=1):
        self.p = p
        # print(p)
        self.compute_masks()
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)

        return x


class AlexCifar100(DynamicWidthModel):
    def __init__(
            self,
            num_classes=100,
            channel_widths=(64, 192, 384, 256, 256),
            hidden_widths=(4096, 4096),
    ):
        super(AlexCifar100, self).__init__()
        self.p = 1
        c1, c2, c3, c4, c5 = channel_widths
        h1, h2 = hidden_widths
        self.features = nn.Sequential(
            nn.Conv2d(3, c1, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(c1, c2, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(c2, c3, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c3, c4, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c4, c5, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2)
        )

        self.adaptive_avg_pool2d = nn.AdaptiveAvgPool2d((6, 6))
        self.flatten = nn.Flatten(start_dim=1)
        self.classifier = nn.Sequential(
            nn.Linear(c5 * 6 * 6, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, num_classes)
        )

    def _active_widths(self, p):
        convs = [self.features[index] for index in (0, 3, 6, 8, 10)]
        return [self._width(layer.out_channels, p) for layer in convs]

    def coverage_masks(self, p=None):
        p = self.p if p is None else float(p)
        c1, c2, c3, c4, c5 = self._active_widths(p)
        h1 = self._width(self.classifier[0].out_features, p)
        h2 = self._width(self.classifier[2].out_features, p)
        masks = {key: torch.zeros_like(value, dtype=torch.bool) for key, value in self._full_coverage().items()}
        widths = [(c1, 3), (c2, c1), (c3, c2), (c4, c3), (c5, c4)]
        for index, (out_width, in_width) in zip((0, 3, 6, 8, 10), widths):
            self._prefix(masks[f"features.{index}.weight"], {0: out_width, 1: in_width})
            self._prefix(masks[f"features.{index}.bias"], {0: out_width})
        self._prefix(masks["classifier.0.weight"], {0: h1, 1: c5 * 6 * 6})
        self._prefix(masks["classifier.0.bias"], {0: h1})
        self._prefix(masks["classifier.2.weight"], {0: h2, 1: h1})
        self._prefix(masks["classifier.2.bias"], {0: h2})
        self._prefix(masks["classifier.4.weight"], {1: h2})
        masks["classifier.4.bias"].fill_(True)
        return masks

    def forward(self, x, p=1):
        self.p = float(p)
        c1, c2, c3, c4, c5 = self._active_widths(self.p)
        widths = [(c1, 3), (c2, c1), (c3, c2), (c4, c3), (c5, c4)]
        for feature_index, (out_width, in_width) in zip((0, 3, 6, 8, 10), widths):
            layer = self.features[feature_index]
            x = F.conv2d(
                x, layer.weight[:out_width, :in_width], layer.bias[:out_width],
                layer.stride, layer.padding, layer.dilation, layer.groups,
            )
            x = self.features[feature_index + 1](x)
            if feature_index in (0, 3, 10):
                x = self.features[feature_index + 2](x)
        x = self.adaptive_avg_pool2d(x)
        x = self.flatten(x)
        h1 = self._width(self.classifier[0].out_features, self.p)
        h2 = self._width(self.classifier[2].out_features, self.p)
        x = F.relu(F.linear(x, self.classifier[0].weight[:h1, :c5 * 6 * 6], self.classifier[0].bias[:h1]))
        x = F.relu(F.linear(x, self.classifier[2].weight[:h2, :h1], self.classifier[2].bias[:h2]))
        x = F.linear(x, self.classifier[4].weight[:, :h2], self.classifier[4].bias)
        return x
class CIFAR10CNN(nn.Module):
    def __init__(self, num_classes):
        super(CIFAR10CNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(32, 64, 5)
        self.fc1 = nn.Linear(64 * 5 * 5, 2048)
        self.output = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 64 * 5 * 5)
        x = F.relu(self.fc1(x))
        x = self.output(x)
        return x


class NextCharacterLSTM(nn.Module):
    def __init__(self, input_size, embed_size, hidden_size, output_size, n_layers):
        super(NextCharacterLSTM, self).__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.embed_size = embed_size
        self.output_size = output_size
        self.n_layers = n_layers

        self.encoder = nn.Embedding(input_size, embed_size)

        self.rnn = \
            nn.LSTM(
                input_size=embed_size,
                hidden_size=hidden_size,
                num_layers=n_layers,
                batch_first=True
            )

        self.decoder = nn.Linear(hidden_size, output_size)

    def forward(self, input_):
        encoded = self.encoder(input_)
        output, _ = self.rnn(encoded)
        output = self.decoder(output)
        output = output.permute(0, 2, 1)  # change dimension to (B, C, T)
        return output


def get_vgg11(n_classes):
    """
    creates VGG11 model with `n_classes` outputs
    :param n_classes:
    :return: nn.Module
    """
    model = models.vgg11(pretrained=True)
    model.classifier[6] = nn.Linear(model.classifier[6].in_features, n_classes)

    return model


def get_squeezenet(n_classes):
    """
    creates SqueezeNet model with `n_classes` outputs
    :param n_classes:
    :return: nn.Module
    """
    model = models.squeezenet1_0(pretrained=True)
    model.classifier[1] = nn.Conv2d(512, n_classes, kernel_size=(1, 1), stride=(1, 1))
    model.num_classes = n_classes

    return model


def get_mobilenet(n_classes):
    """
    creates MobileNet model with `n_classes` outputs
    :param n_classes:
    :return: nn.Module
    """
    model = models.mobilenet_v2(pretrained=True)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, n_classes)

    return model


def get_resnet18(n_classes):
    """
    creates Resnet model with `n_classes` outputs
    :param n_classes:
    :return: nn.Module
    """
    model = models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, n_classes)

    return model


def get_resnet34(n_classes):
    """
    creates Resnet34 model with `n_classes` outputs
    :param n_classes:
    :return: nn.Module
    """
    model = models.resnet34(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, n_classes)

    return model


class FjordFemnistCNN2(nn.Module):
    """
        Implements a model with two convolutional layers followed by pooling, and a final dense layer with 10 units.
    """

    def __init__(self, num_classes):
        super(FjordFemnistCNN2, self).__init__()
        self.conv1 = nn.Conv2d(3, 10, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(10, 20, 5)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(20 * 4 * 4, num_classes)


    def get_stop_idx(self, layer, type="conv", dropout_rate=None):
        if dropout_rate is None:
            stop_idx = -1
        else:
            if type == "conv":
                stop_idx = int(layer.weight.shape[0] * dropout_rate)
            elif type == "lin":
                stop_idx = int(layer.weight.shape[1] * dropout_rate)
        return stop_idx

    def forward(self, x, p=1):
        previous_stop_idx = x.shape[1]
        stop_idx = self.get_stop_idx(self.conv1, type="conv", dropout_rate=p)

        x = F.conv2d(
            x,
            self.conv1.weight[:stop_idx, :previous_stop_idx],
            self.conv1.bias[:stop_idx]
        )

        x = self.pool(F.relu(x))

        # Second conv
        previous_stop_idx = stop_idx
        stop_idx = self.get_stop_idx(self.conv2, type="conv", dropout_rate=p)
        x = F.conv2d(
            x,
            self.conv2.weight[:stop_idx, :previous_stop_idx],
            self.conv2.bias[:stop_idx]
        )
        x = self.pool(F.relu(x))

        x = self.flatten(x)

        stop_idx = self.get_stop_idx(self.fc1, type="lin", dropout_rate=p)
        x = F.linear(x, self.fc1.weight[:, :stop_idx], self.fc1.bias)

        return x


class MedMNISTCNN2(nn.Module):
    """
        Implements a model with two convolutional layers followed by pooling, and a final dense layer with 10 units.
    """


    def __init__(self, num_classes):
            super(MedMNISTCNN2, self).__init__()

            self.layer1 = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=3),
                nn.BatchNorm2d(16),
                nn.ReLU())

            self.layer2 = nn.Sequential(
                nn.Conv2d(16, 16, kernel_size=3),
                nn.BatchNorm2d(16),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2))

            self.layer3 = nn.Sequential(
                nn.Conv2d(16, 64, kernel_size=3),
                nn.BatchNorm2d(64),
                nn.ReLU())

            self.layer4 = nn.Sequential(
                nn.Conv2d(64, 64, kernel_size=3),
                nn.BatchNorm2d(64),
                nn.ReLU())

            self.layer5 = nn.Sequential(
                nn.Conv2d(64, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2, stride=2))

            self.fc = nn.Sequential(
                nn.Linear(64 * 4 * 4, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
                nn.ReLU(),
                nn.Linear(128, num_classes))


    # def set_p(self , p):
    #    self.p = p
    def _masked(self, param, prev_param=None, dim=0):
        if dim == 0:
            _param = param[param.mask]
        else:
            _param = param[:, param.mask]
        if prev_param is not None:
            _param = _param[:, prev_param.mask]
        return _param

    def _get_mask(self, layer, dim=0, dropout_rate=1):
        N = layer.shape[dim]
        mask = np.zeros(N).astype(bool)
        mask[:int(N * dropout_rate)] = True
        return mask

    def compute_masks(self):
        self.layer1[0].weight.mask = self._get_mask(self.layer1[0].weight, dropout_rate=self.p)
        self.layer2[0].weight.mask = self._get_mask(self.layer2[0].weight, dropout_rate=self.p)
        self.layer3[0].weight.mask = self._get_mask(self.layer3[0].weight, dropout_rate=self.p)
        self.layer4[0].weight.mask = self._get_mask(self.layer4[0].weight, dropout_rate=self.p)
        self.layer5[0].weight.mask = self._get_mask(self.layer5[0].weight, dropout_rate=self.p)


        self.fc[0].weight.mask = self._get_mask(self.fc[0].weight, dim=1, dropout_rate=self.p)
        # self.output.weight.mask = self._get_mask(self.output.weight, dim=1, dropout_rate=self.p)

    def forward(self, x, p=1):
        self.p = p
        # print(p)
       # self.compute_masks()


        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        return x


'''

class FjordFemnistCNN(nn.Module):
    """
        Implements a model with two convolutional layers followed by pooling, and a final dense layer with 10 units.
    """

    def __init__(self, num_classes):
        super(FjordFemnistCNN, self).__init__()
        self.conv1 = nn.Conv2d(1, 10, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(10, 20, 5)
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(20 * 4 * 4, num_classes)


    def get_stop_idx(self, layer, type="conv", dropout_rate=None):
        if dropout_rate is None:
            stop_idx = -1
        else:
            if type == "conv":
                stop_idx = int(layer.weight.shape[0] * dropout_rate)
            elif type == "lin":
                stop_idx = int(layer.weight.shape[1] * dropout_rate)
        return stop_idx

    def forward(self, x, p=1):
        previous_stop_idx = x.shape[1]
        stop_idx = self.get_stop_idx(self.conv1, type="conv", dropout_rate=p)

        x = F.conv2d(
            x,
            self.conv1.weight[:stop_idx],
            self.conv1.bias[:stop_idx]
        )
        x = self.pool(F.relu(x))

        # Second conv
        previous_stop_idx = stop_idx
        stop_idx = self.get_stop_idx(self.conv2, type="conv", dropout_rate=p)
        x = F.conv2d(
            x,
            self.conv2.weight[:stop_idx, :previous_stop_idx],
            self.conv2.bias[:stop_idx]
        )
        x = self.pool(F.relu(x))

        x = self.flatten(x)

        stop_idx = self.get_stop_idx(self.fc1, type="lin", dropout_rate=p)
        x = F.linear(x, self.fc1.weight[:, :stop_idx], self.fc1.bias)

        return x

'''
