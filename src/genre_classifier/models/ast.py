import torch

from genre_classifier._vendor.ast.ast_models import ASTModel


class MusicGenreAST(ASTModel):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x.transpose(1, 2))
