import FWCore.ParameterSet.Config as cms

# The SoA layer clusters of EB and HB, merged on the device, in the order of the barrel layer clusters of hltMergeLayerClusters
hltBarrelSoAMergeLayerClusters = cms.EDProducer("HGCalSoAMergeLayerClustersProducer@alpaka",
    alpaka = cms.untracked.PSet(
        backend = cms.untracked.string('')
    ),
    hgcalLayerClustersSoA = cms.VInputTag("hltBarrelSoALayerClustersEB", "hltBarrelSoALayerClustersHB")
)
