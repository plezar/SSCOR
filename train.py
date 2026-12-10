import time
from options.train_options import TrainOptions
from data import create_dataset
from models import create_model
import os

if __name__ == '__main__':
    opt = TrainOptions().parse()
    celldive = opt.dataset_mode == 'celldive'
    if celldive:
        from celldive.training import record_training, seed_training
        seed_training(opt.seed)
    dataset = create_dataset(opt)
    dataset_size = len(dataset)
    print('The number of training images = %d' % dataset_size)
    opt.data_size = dataset_size

    model = create_model(opt)
    model.setup(opt)
    if celldive:
        record_training(opt, model.save_dir)
        visualizer = None
    else:
        from util.visualizer import Visualizer
        visualizer = Visualizer(opt)
    total_iters = 0

    for epoch in range(opt.epoch_count, opt.n_epochs + opt.n_epochs_decay + 1):
        epoch_start_time = time.time()
        iter_data_time = time.time()
        epoch_iter = 0
        if visualizer:
            visualizer.reset()
            model.update_learning_rate()
        for i, data in enumerate(dataset):
            iter_start_time = time.time()
            if total_iters % opt.print_freq == 0:
                t_data = iter_start_time - iter_data_time

            total_iters += opt.batch_size
            epoch_iter += opt.batch_size
            opt.counter = total_iters

            model.set_input(data)
            model.optimize_parameters()

            if visualizer and total_iters % opt.display_freq == 0:
                save_result = total_iters % opt.update_html_freq == 0
                model.compute_visuals()
                visualizer.display_current_results(model.get_current_visuals(), epoch, save_result)

            if total_iters % opt.print_freq == 0:
                losses = model.get_current_losses()
                t_comp = (time.time() - iter_start_time) / opt.batch_size
                if visualizer:
                    visualizer.print_current_losses(epoch, epoch_iter, losses, t_comp, t_data)
                    if opt.display_id > 0:
                        visualizer.plot_current_losses(epoch, float(epoch_iter) / dataset_size, losses)
                else:
                    print(f'Epoch {epoch}, update {i + 1}: {losses}')

            if total_iters % opt.save_latest_freq == 0:
                print('saving the latest model (epoch %d, total_iters %d)' % (epoch, total_iters))
                save_suffix = 'iter_%d' % total_iters if opt.save_by_iter else 'latest'
                model.save_networks(save_suffix)

            iter_data_time = time.time()
        if epoch % opt.save_epoch_freq == 0:
            print('saving the model at the end of epoch %d, iters %d' % (epoch, total_iters))
            model.save_networks('latest')
            model.save_networks(epoch)

        if celldive:
            model.update_learning_rate()
            if epoch == opt.n_epochs + opt.n_epochs_decay and epoch % opt.save_epoch_freq:
                model.save_networks('latest')

        print('End of epoch %d / %d \t Time Taken: %d sec' % (epoch, opt.n_epochs + opt.n_epochs_decay, time.time() - epoch_start_time))
