import FWCore.ParameterSet.Config as cms

from ..modules.hltBarrelRecHitsSoAEBMuonSeeded_cfi import *
from ..modules.hltBarrelPFRecHitsSoAEBMuonSeeded_cfi import *
from ..modules.hltBarrelCLUEsteringEBMuonSeeded_cfi import *
from ..modules.hltBarrelSoALayerClustersEBMuonSeeded_cfi import *
from ..modules.hltBarrelLayerClustersEBMuonSeeded_cfi import *
from ..modules.hltBarrelRecHitsSoAHB_cfi import *
from ..modules.hltBarrelPFRecHitsSoAHB_cfi import *
from ..modules.hltBarrelCLUEsteringHB_cfi import *
from ..modules.hltBarrelSoALayerClustersHB_cfi import *
from ..modules.hltBarrelLayerClustersHB_cfi import *
from ..modules.hltHGCalRecHitMuonSeeded_cfi import *
from ..modules.hltHGCalUncalibRecHitMuonSeeded_cfi import *
from ..modules.hltHgcalDigis_cfi import *
from ..modules.hltHgcalDigisMuonSeeded_cfi import *
from ..modules.hltMergeLayerClustersMuonSeeded_cfi import *
from ..modules.hltParticleFlowRecHitHBHE_cfi import *
from ..sequences.HLTEcalPFClusteringMuonSeededSequence_cfi import *
from ..sequences.HLTHgcalLayerClustersMuonSeededSequence_cfi import *

HLTTICLLocalRecoMuonSeededSequence = cms.Sequence(
    hltHgcalDigis
    + hltHgcalDigisMuonSeeded
    + hltHGCalUncalibRecHitMuonSeeded
    + hltHGCalRecHitMuonSeeded
    + HLTHgcalLayerClustersMuonSeededSequence
    + hltMergeLayerClustersMuonSeeded
)

_HLTTICLLocalRecoMuonSeededSequence_withBarrel = cms.Sequence(
    hltHgcalDigis
    + hltHgcalDigisMuonSeeded
    + hltHGCalUncalibRecHitMuonSeeded
    + hltHGCalRecHitMuonSeeded
    + HLTHgcalLayerClustersMuonSeededSequence
    + HLTEcalPFClusteringMuonSeededSequence
    + hltParticleFlowRecHitHBHE
    + hltBarrelRecHitsSoAEBMuonSeeded
    + hltBarrelPFRecHitsSoAEBMuonSeeded
    + hltBarrelCLUEsteringEBMuonSeeded
    + hltBarrelSoALayerClustersEBMuonSeeded
    + hltBarrelLayerClustersEBMuonSeeded
    + hltBarrelRecHitsSoAHB
    + hltBarrelPFRecHitsSoAHB
    + hltBarrelCLUEsteringHB
    + hltBarrelSoALayerClustersHB
    + hltBarrelLayerClustersHB
    + hltMergeLayerClustersMuonSeeded
)

from Configuration.ProcessModifiers.ticl_barrel_cff import ticl_barrel
ticl_barrel.toReplaceWith(HLTTICLLocalRecoMuonSeededSequence, _HLTTICLLocalRecoMuonSeededSequence_withBarrel)
