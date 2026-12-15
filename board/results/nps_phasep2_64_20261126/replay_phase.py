from functools import partial
from nps_video import main, R0
from phase_graph import open_graph, MODELS

if __name__=='__main__':
    main(open_graph,partial(R0,models=MODELS),'PhaseP2_64')
