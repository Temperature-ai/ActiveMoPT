import hashlib
import os

import torch
from tqdm import tqdm

from utils.utils import get_lr


def _verify_ddp_gradients(model):
    if not torch.distributed.is_initialized():
        raise RuntimeError("Expected distributed training for gradient verification")
    digest = hashlib.sha256()
    count = 0
    for parameter in model.parameters():
        if parameter.requires_grad and parameter.grad is not None:
            grad = parameter.grad.detach().cpu().contiguous().reshape(-1)
            digest.update(grad.view(torch.uint8).numpy().tobytes())
            count += 1
    if count == 0:
        raise RuntimeError("No trainable gradients")
    signatures = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(signatures, (count, digest.hexdigest()))
    if len(set(signatures)) != 1:
        raise RuntimeError(f"DDP gradients differ across ranks: {signatures}")
    if torch.distributed.get_rank() == 0:
        print(f"[DDP] Verified synchronized gradients on {len(signatures)} ranks, {count} tensors", flush=True)


def _assert_batchnorm_eval(model):
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            assert not module.training, f"BatchNorm left in train mode: {name}"


def _append_epoch_loss_components(
    loss_history,
    epoch,
    total_loss,
    detr_loss,
    prompt_aux_loss,
    newquery_gain_loss,
    noharm_rescue_loss,
    noharm_violation_rate,
    rescue_candidate_rate,
    lr,
    val_loss=None,
    acc25=None,
    acc50=None,
    validation_skipped=False,
):
    if loss_history is None:
        return

    os.makedirs(loss_history.log_dir, exist_ok=True)
    log_path = os.path.join(loss_history.log_dir, "epoch_loss_components.txt")
    write_header = not os.path.exists(log_path) or os.path.getsize(log_path) == 0
    val_loss_text = "nan" if val_loss is None else f"{val_loss:.8f}"
    acc25_text = "nan" if acc25 is None else f"{acc25:.8f}"
    acc50_text = "nan" if acc50 is None else f"{acc50:.8f}"

    with open(log_path, "a") as handle:
        if write_header:
            handle.write(
                "epoch\ttotal_loss\tdetr_loss\tprompt_aux_loss\t"
                "newquery_gain_loss\tnoharm_rescue_loss\tnoharm_violation_rate\t"
                "rescue_candidate_rate\tval_loss\tacc25\tacc50\tlr\tvalidation_skipped\n"
            )
        handle.write(
            f"{epoch}\t{total_loss:.8f}\t{detr_loss:.8f}\t{prompt_aux_loss:.8f}\t"
            f"{newquery_gain_loss:.8f}\t{noharm_rescue_loss:.8f}\t"
            f"{noharm_violation_rate:.8f}\t{rescue_candidate_rate:.8f}\t"
            f"{val_loss_text}\t{acc25_text}\t{acc50_text}\t"
            f"{lr:.8g}\t{int(validation_skipped)}\n"
        )

    if hasattr(loss_history, "writer"):
        loss_history.writer.add_scalar("loss/detr_loss", detr_loss, epoch)
        loss_history.writer.add_scalar("loss/prompt_aux_loss", prompt_aux_loss, epoch)
        loss_history.writer.add_scalar("loss/newquery_gain_loss", newquery_gain_loss, epoch)
        loss_history.writer.add_scalar("loss/noharm_rescue_loss", noharm_rescue_loss, epoch)
        loss_history.writer.add_scalar("loss/noharm_violation_rate", noharm_violation_rate, epoch)
        loss_history.writer.add_scalar("loss/rescue_candidate_rate", rescue_candidate_rate, epoch)
        if val_loss is not None:
            loss_history.writer.add_scalar("loss/val_loss", val_loss, epoch)


def _maybe_save_best_train_loss(model, save_dir, loss_history, epoch, newquery_gain_loss, gain_loss_present_steps):
    if gain_loss_present_steps <= 0:
        return

    best_attr = "best_train_newquery_gain_loss"
    previous_best = getattr(loss_history, best_attr, None) if loss_history is not None else None
    if previous_best is None or newquery_gain_loss <= previous_best:
        if loss_history is not None:
            setattr(loss_history, best_attr, newquery_gain_loss)
        print(
            "Save best train model to best_train_loss.pth "
            f"(newquery_gain_loss={newquery_gain_loss:.6f}, epoch={epoch})"
        )
        torch.save(model.state_dict(), os.path.join(save_dir, "best_train_loss.pth"))


def fit_one_epoch(model_train, model, detr_loss, feature_loss, loss_history, eval_callback, optimizer, epoch,
                  epoch_step, epoch_step_val, gen, gen_val, Epoch, cuda, fp16, scaler, save_period, save_dir, num_val,
                  local_rank=0, use_multiview=False, skip_val=False):
    loss = 0
    val_loss = 0
    DETR = 0
    aux_loss = 0
    gain_loss = 0
    gain_loss_present_steps = 0
    noharm_rescue_loss = 0
    noharm_rescue_present_steps = 0
    noharm_violation_rate = 0
    rescue_candidate_rate = 0
    if local_rank == 0:
        print('Start Train')
        pbar = tqdm(total=epoch_step, desc=f'Epoch {epoch + 1}/{Epoch}', postfix=dict, mininterval=0.3)
    model_train.train()
    freeze_bn_model = model_train.module if hasattr(model_train, 'module') else model_train
    if hasattr(freeze_bn_model, 'freeze_bn'):
        freeze_bn_model.freeze_bn()
    if os.environ.get("ACTIVEMOPT_DEBUG_BN") == "1":
        _assert_batchnorm_eval(freeze_bn_model)
    for iteration, batch in enumerate(gen):
        if iteration >= epoch_step:
            break
        loss_value = 0
        q_img, re_img, q_xys, q_boxes, targets, re_mask, texts = batch[:7]
        selected_prompts = None
        if (
            use_multiview
            and iteration == 0
            and local_rank == 0
            and os.environ.get("ACTIVEMOPT_DEBUG_BATCH") == "1"
        ):
            pair_count = q_img.shape[0]
            view_count = q_img.shape[1] if q_img.dim() == 5 else q_img.shape[0]
            print(
                "[multiview batch] "
                f"pair_count={pair_count} "
                f"view_count={view_count} "
                f"q_imgs.shape={tuple(q_img.shape)} "
                f"re_imgs.shape={tuple(re_img.shape)} "
                f"q_xys.shape={tuple(q_xys.shape)} "
                f"len(texts)={len(texts)} "
                f"len(targets)={len(targets)}"
            )
        # print(q_img.shape)
        # print(re_img.shape)
        # print(q_xys.shape)
        # print(q_boxes.shape)
        # print(targets.shape)

        with torch.no_grad():
            if cuda:
                q_img = q_img.cuda(local_rank)
                reimg = re_img.cuda(local_rank)
                q_xys = q_xys.cuda(local_rank)
                q_boxes = q_boxes.cuda(local_rank)
                targets = [{key: ann[key].cuda(local_rank) for key in ann} for ann in targets]
                # re_mask = re_mask.cuda(local_rank)
        # ----------------------#
        #   清零梯度
        # ----------------------#
        optimizer.zero_grad()
        gain_loss_value = 0.0
        gain_loss_present = False
        noharm_rescue_value = 0.0
        noharm_rescue_present = False
        noharm_violation_value = 0.0
        rescue_candidate_value = 0.0
        if not fp16:
            # ----------------------#
            #   前向传播
            # ----------------------#
            if use_multiview:
                forward_model = model_train
                if not isinstance(model_train, torch.nn.parallel.DistributedDataParallel):
                    forward_model = freeze_bn_model.forward_mv
                outputs = forward_model(q_img, reimg, q_xys, q_boxes, texts)
            else:
                outputs = model_train(q_img, reimg, q_xys, q_boxes, texts)
            detr_loss_dict = detr_loss(outputs, targets)
            soft_gain = detr_loss_dict.get('loss_soft_gain')
            if soft_gain is not None:
                gain_loss_value = soft_gain.detach().item()
                gain_loss_present = True
            noharm_rescue = detr_loss_dict.get('loss_noharm_rescue')
            if noharm_rescue is not None:
                noharm_rescue_value = noharm_rescue.detach().item()
                noharm_rescue_present = True
            noharm_violation = detr_loss_dict.get('noharm_violation_rate')
            if noharm_violation is not None:
                noharm_violation_value = noharm_violation.detach().item()
            rescue_candidate = detr_loss_dict.get('rescue_candidate_rate')
            if rescue_candidate is not None:
                rescue_candidate_value = rescue_candidate.detach().item()
            weight_dict = detr_loss.weight_dict
            DETR_LOSS = sum(detr_loss_dict[k] * weight_dict[k] for k in detr_loss_dict.keys() if k in weight_dict)
            loss_value += DETR_LOSS

            aux1, aux2 = feature_loss(outputs['aux_out'], selected_prompts)
            loss_value += aux1
            # ----------------------#
            #   反向传播
            # ----------------------#
            loss_value.backward()
            if epoch == 0 and iteration == 0 and os.environ.get("ACTIVEMOPT_DEBUG_DDP") == "1":
                _verify_ddp_gradients(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            optimizer.step()
        else:
            from torch.amp import autocast
            with autocast("cuda", dtype=torch.bfloat16):
                # ----------------------#
                #   前向传播
                # ----------------------#
                if use_multiview:
                    forward_model = model_train
                    if not isinstance(model_train, torch.nn.parallel.DistributedDataParallel):
                        forward_model = freeze_bn_model.forward_mv
                    outputs = forward_model(q_img, reimg, q_xys, q_boxes, texts)
                else:
                    outputs = model_train(q_img, reimg, q_xys, q_boxes, texts)
                detr_loss_dict = detr_loss(outputs, targets)
                soft_gain = detr_loss_dict.get('loss_soft_gain')
                if soft_gain is not None:
                    gain_loss_value = soft_gain.detach().item()
                    gain_loss_present = True
                noharm_rescue = detr_loss_dict.get('loss_noharm_rescue')
                if noharm_rescue is not None:
                    noharm_rescue_value = noharm_rescue.detach().item()
                    noharm_rescue_present = True
                noharm_violation = detr_loss_dict.get('noharm_violation_rate')
                if noharm_violation is not None:
                    noharm_violation_value = noharm_violation.detach().item()
                rescue_candidate = detr_loss_dict.get('rescue_candidate_rate')
                if rescue_candidate is not None:
                    rescue_candidate_value = rescue_candidate.detach().item()
                weight_dict = detr_loss.weight_dict
                DETR_LOSS = sum(detr_loss_dict[k] * weight_dict[k] for k in detr_loss_dict.keys() if k in weight_dict)
                loss_value += DETR_LOSS
                aux1, aux2 = feature_loss(outputs['aux_out'], selected_prompts)
                loss_value += aux1

            # ----------------------#
            #   反向传播
            # ----------------------#
            scaler.scale(loss_value).backward()
            if epoch == 0 and iteration == 0 and os.environ.get("ACTIVEMOPT_DEBUG_DDP") == "1":
                _verify_ddp_gradients(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()

        # ema.update(model_train)

        loss += loss_value.item()
        aux_loss += aux1.item()
        DETR += DETR_LOSS.item()
        gain_loss += gain_loss_value
        gain_loss_present_steps += int(gain_loss_present)
        noharm_rescue_loss += noharm_rescue_value
        noharm_rescue_present_steps += int(noharm_rescue_present)
        noharm_violation_rate += noharm_violation_value
        rescue_candidate_rate += rescue_candidate_value
        if local_rank == 0:
            pbar.set_postfix(**{'detr_loss': DETR / (iteration + 1),
                                'aux_loss': aux_loss / (iteration + 1),
                                'newquery_gain_loss_batch': gain_loss_value,
                                'newquery_gain_loss': gain_loss / (iteration + 1),
                                'newquery_gain_present': int(gain_loss_present),
                                'noharm_rescue_loss_batch': noharm_rescue_value,
                                'noharm_rescue_loss': noharm_rescue_loss / (iteration + 1),
                                'noharm_violation_rate': noharm_violation_rate / (iteration + 1),
                                'rescue_candidate_rate': rescue_candidate_rate / (iteration + 1),
                                'noharm_rescue_present': int(noharm_rescue_present),
                                'lr': get_lr(optimizer)})
            pbar.update(1)

    if local_rank == 0:
        pbar.close()
        print('Finish Train')
    if skip_val:
        if local_rank == 0:
            avg_total_loss = loss / epoch_step
            avg_detr_loss = DETR / epoch_step
            avg_aux_loss = aux_loss / epoch_step
            avg_gain_loss = gain_loss / epoch_step
            avg_noharm_rescue_loss = noharm_rescue_loss / epoch_step
            avg_noharm_violation_rate = noharm_violation_rate / epoch_step
            avg_rescue_candidate_rate = rescue_candidate_rate / epoch_step
            current_lr = get_lr(optimizer)
            loss_history.append_loss(epoch + 1, avg_total_loss, 0, 0, 0)
            _append_epoch_loss_components(
                loss_history,
                epoch + 1,
                avg_total_loss,
                avg_detr_loss,
                avg_aux_loss,
                avg_gain_loss,
                avg_noharm_rescue_loss,
                avg_noharm_violation_rate,
                avg_rescue_candidate_rate,
                current_lr,
                validation_skipped=True,
            )

            print('Epoch:' + str(epoch + 1) + '/' + str(Epoch))
            print('Total Loss: %.3f || newquery_gain_loss: %.4f || newquery_gain_present_steps: %d/%d || noharm_rescue_loss: %.4f || noharm_rescue_present_steps: %d/%d || noharm_violation_rate: %.4f || rescue_candidate_rate: %.4f || prompt_aux_loss: %.4f || validation skipped' % (avg_total_loss, avg_gain_loss, gain_loss_present_steps, epoch_step, avg_noharm_rescue_loss, noharm_rescue_present_steps, epoch_step, avg_noharm_violation_rate, avg_rescue_candidate_rate, avg_aux_loss))

            _maybe_save_best_train_loss(
                model,
                save_dir,
                loss_history,
                epoch + 1,
                avg_gain_loss,
                gain_loss_present_steps,
            )
            if save_period > 0 and (epoch + 1) % save_period == 0:
                epoch_path = os.path.join(save_dir, "ep%03d.pth" % (epoch + 1))
                print("Save epoch model to %s" % epoch_path)
                torch.save(model.state_dict(), epoch_path)
            torch.save(model.state_dict(), os.path.join(save_dir, "last.pth"))
        return

    if local_rank == 0:
        print('Start Validation')
        pbar = tqdm(total=epoch_step_val, desc=f'Epoch {epoch + 1}/{Epoch}', postfix=dict, mininterval=0.3)

    # model_train_eval = ema.ema
    model_train_eval = model_train.eval()

    for iteration, batch in enumerate(gen_val):
        if iteration >= epoch_step_val:
            break
        q_img, re_img, q_xys, q_boxes, targets, re_mask, texts = batch[:7]
        with torch.no_grad():
            if cuda:
                q_img = q_img.cuda(local_rank)
                reimg = re_img.cuda(local_rank)
                q_xys = q_xys.cuda(local_rank)
                q_boxes = q_boxes.cuda(local_rank)
                targets = [{key: ann[key].cuda(local_rank) for key in ann} for ann in targets]
                # re_mask = re_mask.cuda(local_rank)
            # ----------------------#
            #   清零梯度
            # ----------------------#
            optimizer.zero_grad()
            # ----------------------#
            #   前向传播
            # ----------------------#
            outputs = model_train_eval(q_img, reimg, q_xys, q_boxes, texts)
            loss_value = detr_loss(outputs, targets)
            weight_dict = detr_loss.weight_dict
            loss_value = sum(loss_value[k] * weight_dict[k] for k in loss_value.keys() if k in weight_dict)

        val_loss += loss_value.item()
        if local_rank == 0:
            pbar.set_postfix(**{'val_loss': val_loss / (iteration + 1)})
            pbar.update(1)

    if local_rank == 0:
        pbar.close()
        print('Finish Validation')
        acc_25, acc_50, acc_25_topk3, acc_50_topk3, acc_25_topk5, acc_50_topk5 = eval_callback.on_epoch_end(epoch + 1, model_train_eval)
        acc_25, acc_50, acc_25_topk3, acc_50_topk3, acc_25_topk5, acc_50_topk5 = acc_25 / num_val, acc_50 / num_val, acc_25_topk3 / num_val, acc_50_topk3 / num_val, acc_25_topk5 / num_val, acc_50_topk5 / num_val
        avg_acc = acc_25 * 0.5 + acc_50 * 0.5
        avg_total_loss = loss / epoch_step
        avg_detr_loss = DETR / epoch_step
        avg_aux_loss = aux_loss / epoch_step
        avg_gain_loss = gain_loss / epoch_step
        avg_noharm_rescue_loss = noharm_rescue_loss / epoch_step
        avg_noharm_violation_rate = noharm_violation_rate / epoch_step
        avg_rescue_candidate_rate = rescue_candidate_rate / epoch_step
        avg_val_loss = val_loss / epoch_step_val
        current_lr = get_lr(optimizer)
        loss_history.append_loss(epoch + 1, avg_total_loss, avg_acc, acc_25, acc_50)
        _append_epoch_loss_components(
            loss_history,
            epoch + 1,
            avg_total_loss,
            avg_detr_loss,
            avg_aux_loss,
            avg_gain_loss,
            avg_noharm_rescue_loss,
            avg_noharm_violation_rate,
            avg_rescue_candidate_rate,
            current_lr,
            val_loss=avg_val_loss,
            acc25=acc_25,
            acc50=acc_50,
        )

        print('Epoch:' + str(epoch + 1) + '/' + str(Epoch))
        print('Total Loss: %.3f || newquery_gain_loss: %.4f || newquery_gain_present_steps: %d/%d || noharm_rescue_loss: %.4f || noharm_rescue_present_steps: %d/%d || noharm_violation_rate: %.4f || rescue_candidate_rate: %.4f || prompt_aux_loss: %.4f || acc_25: %.4f || acc_50: %.4f || acc_25_top3: %.4f || acc_50_top3: %.4f || acc_25_top5: %.4f || acc_50_top5: %.4f' % (avg_total_loss, avg_gain_loss, gain_loss_present_steps, epoch_step, avg_noharm_rescue_loss, noharm_rescue_present_steps, epoch_step, avg_noharm_violation_rate, avg_rescue_candidate_rate, avg_aux_loss, acc_25, acc_50, acc_25_topk3, acc_50_topk3, acc_25_topk5, acc_50_topk5))

        # -----------------------------------------------#
        #   保存权值
        # -----------------------------------------------#

        if len(loss_history.acc) <= 1 or avg_acc >= max(loss_history.acc):
            print('Save best model to best.pth')
            torch.save(model.state_dict(), os.path.join(save_dir, "best.pth"))

        _maybe_save_best_train_loss(
            model,
            save_dir,
            loss_history,
            epoch + 1,
            avg_gain_loss,
            gain_loss_present_steps,
        )
        if save_period > 0 and (epoch + 1) % save_period == 0:
            epoch_path = os.path.join(save_dir, "ep%03d.pth" % (epoch + 1))
            print("Save epoch model to %s" % epoch_path)
            torch.save(model.state_dict(), epoch_path)
        torch.save(model.state_dict(), os.path.join(save_dir, "last.pth"))
