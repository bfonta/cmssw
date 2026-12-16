import FWCore.ParameterSet.Config as cms

from ..modules.hltFilteredLayerClustersCLUE3DBarrel_cfi import *
from ..modules.hltTiclSeedingGlobal_cfi import *
from ..modules.hltTiclTrackstersCLUE3DBarrel_cfi import *
from ..sequences.HLTTiclCLUEsteringBarrelSequence_cfi import *

HLTTiclTrackstersCLUE3DBarrelStepSequence = cms.Sequence(hltFilteredLayerClustersCLUE3DBarrel+hltTiclSeedingGlobal+hltTiclTrackstersCLUE3DBarrel)

# ticl_dev: the barrel tracksters are built on the device with CLUEstering
from Configuration.ProcessModifiers.ticl_barrel_cff import ticl_barrel
from Configuration.ProcessModifiers.ticl_dev_cff import ticl_dev
(ticl_barrel & ticl_dev).toReplaceWith(HLTTiclTrackstersCLUE3DBarrelStepSequence, cms.Sequence(hltTiclSeedingGlobal+HLTTiclCLUEsteringBarrelSequence))
