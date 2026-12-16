import FWCore.ParameterSet.Config as cms

# The barrel PCA uses all the layer clusters: EB is a single layer, so the cleaning would keep one of them.
# The barrel does not need the geometry (the electromagnetic energy is that of ECAL).
hltTiclSoATrackstersBarrel = cms.EDProducer("HGCalSoATrackstersProducer@alpaka",
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    ),
    detector = cms.string('Barrel'),
    hgcalLayerClustersSoA = cms.InputTag("hltBarrelSoAMergeLayerClusters"),
    hgcalLayerClustersTrackstersSoA = cms.InputTag("hltTiclCLUEsteringBarrel"),
    usePCACleaning = cms.bool(False)
)
