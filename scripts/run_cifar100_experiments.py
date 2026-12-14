from run_experiments import main


if __name__ == "__main__":
    main(dataset="cifar-100", shots=(1, 2, 4, 8, 16))
