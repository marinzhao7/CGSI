import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.autograd import Variable
import numpy as np

class DepthLoss(nn.Module):
    """ Depth Loss """
    def __init__(self, loss='l1', ignore_index = 0):
        super(DepthLoss, self).__init__()
        if loss == 'l1':
            self.loss = torch.nn.L1Loss()
        elif loss == 'mse':
            self.loss = torch.nn.MSELoss()
        else:
            raise ValueError('Loss %s currently not supported' %(self.loss))

        self.ignore_index = ignore_index

    def forward(self, prediction, ground_truth):
        mask = (ground_truth != self.ignore_index)
        return self.loss(torch.masked_select(prediction, mask), torch.masked_select(ground_truth, mask))


class BerhuLoss(nn.Module):
    """ Inverse Huber Loss """
    def __init__(self, ignore_index = 1):
        super(BerhuLoss, self).__init__()
        self.ignore_index = ignore_index
        self.l1 = torch.nn.L1Loss(reduction = 'none')

    def forward(self, prediction, ground_truth, imagemask=None):
        if imagemask is not None:
            mask = (ground_truth != self.ignore_index) & imagemask.to(torch.bool)
        else:
            mask = (ground_truth != self.ignore_index)
        difference = self.l1(torch.masked_select(prediction, mask), torch.masked_select(ground_truth, mask))
        with torch.no_grad():
            c = 0.2*torch.max(difference)
            mask = (difference <= c)

        lin = torch.masked_select(difference, mask)
        num_lin = lin.numel()

        non_lin = torch.masked_select(difference, ~mask)
        num_non_lin = non_lin.numel()

        total_loss_lin = torch.sum(lin)
        total_loss_non_lin = torch.sum((torch.pow(non_lin, 2) + (c**2))/(2*c))

        return (total_loss_lin + total_loss_non_lin)/(num_lin + num_non_lin)