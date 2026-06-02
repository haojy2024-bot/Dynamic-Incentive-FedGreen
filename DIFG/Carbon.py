
def carbonEmission(modelSize , uploadRate , downloadRate  , eRouter , eClient, numberClient, numberEpoches , frequency , numberofsmaples , workload , pArr , energyC , carbonIntensity):
    records = carbonEmissionRecords(
        modelSize,
        uploadRate,
        downloadRate,
        eRouter,
        eClient,
        numberClient,
        numberEpoches,
        frequency,
        numberofsmaples,
        workload,
        pArr,
        energyC,
        carbonIntensity
    )
    comuCarbon = sum(record["communication_carbon"] for record in records)
    compCarbon = sum(record["computation_carbon"] for record in records)
    return comuCarbon ,compCarbon


def carbonEmissionRecords(modelSize , uploadRate , downloadRate  , eRouter , eClient, numberClient, numberEpoches , frequency , numberofsmaples , workload , pArr , energyC , carbonIntensity):
    """Return per-client carbon records with the FedGreen p^2 scaling."""
    records = []
    computationparam = (numberEpoches * numberofsmaples * workload) / frequency
    for i in range(numberClient):
        p_i = pArr[i]
        comutemp , comptemp = energy(
            modelSize * p_i * p_i,
            uploadRate,
            downloadRate,
            eRouter,
            eClient,
            p_i * p_i * computationparam,
            energyC[i]
        )
        communication_carbon = comutemp * carbonIntensity[i]
        computation_carbon = comptemp * carbonIntensity[i]
        records.append({
            "communication_energy": comutemp,
            "computation_energy": comptemp,
            "communication_carbon": communication_carbon,
            "computation_carbon": computation_carbon,
            "total_carbon": communication_carbon + computation_carbon,
        })
    return records
def energy(modelSize , uploadRate , downloadRate  , eRouter , eClient, time , energyrate):
    return communicationEnergy(modelSize , uploadRate, downloadRate  , eRouter , eClient), computationEnergy(time , energyrate)

def communicationEnergy(modelSize , uploadRate , downloadRate  , eRouter , eClient):

    totalEnergy = modelSize * (1 /uploadRate + 1/downloadRate)*(eRouter + eClient)
    return totalEnergy

def computationEnergy(time , energyrate):
    totalEnergy = time * energyrate

    return totalEnergy
