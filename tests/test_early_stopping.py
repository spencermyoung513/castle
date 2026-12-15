from unittest import TestCase
from unittest.mock import Mock, patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from castle.datamodule import EmbeddingDataModule
from castle.models.creg import ConceptRegularizedModel, CregHead


class EarlyStoppingTests(TestCase):
    def test_restore_best_weights_without_logger(self) -> None:
        data = Mock(spec=EmbeddingDataModule, embed_dim=2, num_classes=2)
        loader = DataLoader(TensorDataset(torch.eye(2), torch.arange(2)), batch_size=2)
        data.train_dataloader.return_value = loader
        data.val_dataloader.return_value = loader
        weights: list[torch.Tensor] = []

        def validate(head: CregHead, batch: tuple[torch.Tensor, torch.Tensor]) -> None:
            weights.append(head.linear.weight.detach().clone())
            accuracy = [0.5, 0.55, 0.4, 0.3][head.current_epoch]
            head.log("val/acc", accuracy, logger=False)

        for limit, expected in [(10, 3), (2, 2)]:
            with (
                self.subTest(limit=limit),
                patch.object(CregHead, "validation_step", validate),
            ):
                weights.clear()
                model = ConceptRegularizedModel(
                    1,
                    torch.eye(2),
                    device="cpu",
                    num_epochs=limit,
                    patience=2,
                    min_delta=0.1,
                )
                model.fit(data)
                self.assertEqual(len(weights), expected)
                torch.testing.assert_close(model.classifier.linear.weight, weights[1])
