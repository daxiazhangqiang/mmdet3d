from mmdet.evaluation.evaluator import MultiDatasetsEvaluator
from mmdet3d.registry import EVALUATOR


@EVALUATOR.register_module()
class MultiDatasetsEvaluatorExt(MultiDatasetsEvaluator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    @property
    def dataset_meta(self):
        """Optional[dict]: Meta info of the dataset."""
        return self._dataset_meta

    @dataset_meta.setter
    def dataset_meta(self, dataset_meta: dict) -> None:
        """Set the dataset meta info to the evaluator and it's metrics."""
        self._dataset_meta = dataset_meta
        if 'dataset_flag' in self.dataset_meta:
            for i, metric in enumerate(self.metrics):
                if hasattr(metric, 'process_dataset_flag'):
                    # list
                    flag = getattr(metric, 'process_dataset_flag')[0]
                else:
                    flag = i
                metric.dataset_meta = self.dataset_meta['origin_metainfo'][flag]
    