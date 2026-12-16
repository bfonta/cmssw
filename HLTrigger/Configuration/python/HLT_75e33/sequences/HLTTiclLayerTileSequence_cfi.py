import FWCore.ParameterSet.Config as cms

from ..modules.hltTiclLayerTileProducer_cfi import *
from ..modules.hltTiclLayerTileBarrelProducer_cfi import *

HLTTiclLayerTileSequence = cms.Sequence(hltTiclLayerTileProducer)

from Configuration.ProcessModifiers.ticl_barrel_cff import ticl_barrel
ticl_barrel.toReplaceWith(HLTTiclLayerTileSequence, cms.Sequence(hltTiclLayerTileProducer+hltTiclLayerTileBarrelProducer))

# ticl_dev: the barrel tracksters are built on the device, without layer tiles
from Configuration.ProcessModifiers.ticl_dev_cff import ticl_dev
(ticl_barrel & ticl_dev).toReplaceWith(HLTTiclLayerTileSequence, cms.Sequence(hltTiclLayerTileProducer))
