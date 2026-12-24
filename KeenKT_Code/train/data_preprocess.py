"""Convert the source file and split by student, independent of the working directory."""
import argparse
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))

from preprocess.split_datasets import main as split_concept
from preprocess.split_datasets_que import main as split_question
from preprocess import data_proprocess


dname2paths = {
    "assist2009": "../data/assist2009/skill_builder_data_corrected_collapsed.csv",
    "assist2012": "../data/assist2012/2012-2013-data-with-predictions-4-final.csv",
    "assist2015": "../data/assist2015/2015_100_skill_builders_main_problems.csv",
    "algebra2005": "../data/algebra2005/algebra_2005_2006_train.txt",
    "bridge2algebra2006": "../data/bridge2algebra2006/bridge_to_algebra_2006_2007_train.txt",
    "statics2011": "../data/statics2011/AllData_student_step_2011F.csv",
    "nips_task34": "../data/nips_task34/train_task_3_4.csv",
    "poj": "../data/poj/poj_log.csv",
    "slepemapy": "../data/slepemapy/answer.csv",
    "assist2017": "../data/assist2017/anonymized_full_release_competition_dataset.csv",
    "junyi2015": "../data/junyi2015/junyi_ProblemLog_original.csv",
    "ednet": "../data/ednet/",
    "ednet5w": "../data/ednet/",
    "peiyou": "../data/peiyou/grade3_students_b_200.csv"
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dataset_name", default="assist2015", choices=dname2paths)
    parser.add_argument("-f", "--file_path", type=Path, help="Override the raw input file")
    parser.add_argument("-m", "--min_seq_len", type=int, default=3)
    parser.add_argument("-l", "--maxlen", type=int, default=200)
    parser.add_argument("-k", "--kfold", type=int, default=5)
    parser.add_argument("--standard_only", action="store_true",
                        help="Only create training, validation and ordinary test sequences")
    args = parser.parse_args()
    if not 2 <= args.min_seq_len <= args.maxlen or args.kfold < 2:
        parser.error("Require 2 <= min_seq_len <= maxlen and kfold >= 2.")
    name = args.dataset_name
    source = args.file_path or CODE_DIR / "train" / dname2paths[name]
    source = source.expanduser().resolve()
    if not source.exists():
        parser.error(f"Missing input file: {source}. Supply --file_path.")
    folder, prepared = data_proprocess.process_raw_data(name, {name: str(source)})
    config = CODE_DIR / "configs" / "data_config.json"
    # KeenKT always reads the current CSV. Never delete other files in the data directory.
    split_concept(folder, prepared, name, config, args.min_seq_len, args.maxlen,
                  args.kfold, standard_only=args.standard_only)
    if not args.standard_only:
        split_question(folder, prepared, name, config, args.min_seq_len, args.maxlen, args.kfold)


if __name__ == "__main__":
    main()
