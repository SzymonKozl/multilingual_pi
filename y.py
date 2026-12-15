import argparse


parser = argparse.ArgumentParser()
parser.add_argument("--test", nargs='+', choices=['a', 'b', 'c'], default=['a', 'c'])


args = parser.parse_args()


print(args.test)