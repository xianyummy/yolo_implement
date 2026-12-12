"""Multi-task output distillation for YOLOP training."""

import torch
import torch.nn.functional as F


class TeacherTargets:
    def __init__(self, teacher, weight, *, student=None, feature_layers=(), lane_only=False, lane_detail=False):
        self.teacher = teacher.eval().requires_grad_(False)
        self.weight = weight
        self.outputs = None
        self.lane_only = lane_only
        self.lane_detail = lane_detail
        self.feature_layers = tuple(feature_layers)
        self.teacher_features = {}
        self.student_features = {}
        for index in self.feature_layers:
            self.teacher.model[index].register_forward_hook(self._record(self.teacher_features, index))
            student.model[index].register_forward_hook(self._record(self.student_features, index, student))

    @staticmethod
    def _record(features, index, student=None):
        def save(_module, _inputs, output):
            if student is None or student.training:
                features[index] = output
        return save

    def capture(self, student, inputs):
        if student.training:
            with torch.no_grad():
                self.outputs = self.teacher(inputs[0])

    def loss(self, student_outputs):
        if self.outputs is None:
            raise RuntimeError("Teacher predictions were not generated for this batch.")
        (_, teacher_det), teacher_da, teacher_ll = self.outputs
        self.outputs = None
        student_det, student_da, student_ll = student_outputs

        def detection_loss(student, teacher):
            student = student.float().sigmoid()
            teacher = teacher.float().sigmoid()
            confidence = teacher[..., 4].square()
            objectness = F.mse_loss(student[..., 4], teacher[..., 4])
            box_class = (student - teacher).square()[..., [0, 1, 2, 3, 5]].mean(dim=-1)
            return objectness + (confidence * box_class).sum() / confidence.sum().clamp_min(1)

        def mask_loss(student, teacher):
            teacher = teacher.float()
            # Increase the contribution of pixels the teacher considers foreground.
            weights = 1 + 4 * teacher[:, 1:2]
            return ((student.float() - teacher).square() * weights).mean()

        if self.lane_only or self.lane_detail:
            student_margin = student_ll[:, 1].float() - student_ll[:, 0].float()
            teacher_margin = teacher_ll[:, 1].float() - teacher_ll[:, 0].float()
            weights = 1 + 12 * (teacher_margin > 0)
            margin_loss = ((student_margin - teacher_margin).square() * weights).sum() / weights.sum()
        if self.lane_only:
            output_loss = margin_loss
        else:
            detection = torch.stack([
                detection_loss(student, teacher)
                for student, teacher in zip(student_det, teacher_det, strict=True)
            ]).mean()
            output_loss = detection + mask_loss(student_da, teacher_da) + mask_loss(student_ll, teacher_ll)
            if self.lane_detail:
                output_loss = output_loss + 0.35 * margin_loss
        feature_losses = []
        for index in self.feature_layers:
            reference = self.teacher_features.pop(index).float()
            projected = self.student_features.pop(index).float()
            feature_losses.append(F.mse_loss(projected, reference) / reference.square().mean().clamp_min(0.05))
        if feature_losses:
            output_loss = output_loss + 0.2 * torch.stack(feature_losses).mean()
        return self.weight * output_loss
