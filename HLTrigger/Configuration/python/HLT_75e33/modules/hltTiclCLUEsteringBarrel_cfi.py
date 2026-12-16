import FWCore.ParameterSet.Config as cms

hltTiclCLUEsteringBarrel = cms.EDProducer("BarrelCLUEsteringTrackstersProducer@alpaka",
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    ),
    deltac = cms.float(1.5),
    layerClustersSoA = cms.InputTag("hltBarrelSoAMergeLayerClusters"),
    layerScale = cms.float(4),
    minLayerClusters = cms.uint32(1),
    outlierDistance = cms.float(6),
    rhoc = cms.vdouble(0.5, 0.5),
    sameLayerNeighbours = cms.bool(False),
    seedingDistance = cms.float(3),
    sigmaT = cms.vdouble(0.0175, 0.087)
)
