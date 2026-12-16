import FWCore.ParameterSet.Config as cms

from ..modules.hltBarrelSoAMergeLayerClusters_cfi import *
from ..modules.hltTiclCLUEsteringBarrel_cfi import *
from ..modules.hltTiclSoATrackstersBarrel_cfi import *
from ..modules.hltTiclTrackstersCLUEsteringBarrel_cfi import *

# The barrel tracksters with CLUEstering on the device (ticl_barrel & ticl_dev), in place of the legacy CLUE3D ones
HLTTiclCLUEsteringBarrelSequence = cms.Sequence(hltBarrelSoAMergeLayerClusters+hltTiclCLUEsteringBarrel+hltTiclSoATrackstersBarrel+hltTiclTrackstersCLUEsteringBarrel)
