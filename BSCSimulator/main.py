import datetime
import logging

from .experiments import exp1, exp2, exp3, precompute_exp3, allo_incidence_tuning, bayes_opt_tuning, unpack_previous_evaluations


RANDOM_SEED = 20220228

now = datetime.datetime.now().strftime('%Y%m%d')
logging.basicConfig(filename=f'out/hpc_bsc_{now}.log', level=logging.DEBUG,
                    format='%(asctime)s %(levelname)s %(name)s %(message)s')
logger = logging.getLogger(__name__)


def main():
    # exp1()
    # exp2(['Extended', 'Limited', 'ABOD'])
    exp3(['Extended'], replications=1, anticipation=[True, False, False], weights=[0.578, 0, 0, 0.061, 0.361], cpus=5)
    import time
    # time.sleep(69)
    # exp3(['Extended'], replications=10, anticipation=[True, False, False], weights=[0.578, 0, 0, 0.061, 0.361], cpus=5)
    # precompute_exp3(['Extended'], cpus=5)
    # allo_incidence_tuning()
    # bayes_opt_tuning(15, 65)
    return


if __name__ == "__main__":
    try:
        main()
    except (Exception, KeyboardInterrupt):
        logger.exception('Exiting due to error.')
