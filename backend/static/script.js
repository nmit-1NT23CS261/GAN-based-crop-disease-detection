function detectDisease() {

    let fileInput = document.getElementById("imageInput");

    let file = fileInput.files[0];

    if (!file) {
        alert("Please select an image first.");
        return;
    }

    let formData = new FormData();

    formData.append("file", file);

    fetch("/predict", {
        method: "POST",
        body: formData
    })

    .then(response => response.json())

    .then(data => {

        if (data.error) {
            alert(data.error);
            return;
        }

        // ================= SHOW PREDICTION =================

        document.getElementById("result").innerHTML =

            "<h2>Prediction: " + data.prediction + "</h2>" +

            "<h3>Confidence: " + data.confidence + "%</h3>";

        // ================= CLEAR OLD GAN IMAGE =================

        document.getElementById("ganResult").innerHTML = "";
    })

    .catch(error => {

        console.error("Error:", error);

        alert("Prediction failed");
    });
}

function generateImage() {

    fetch("/generate")

    .then(response => response.json())

    .then(data => {

        if (data.error) {
            alert(data.error);
            return;
        }

        // ================= SHOW GENERATED IMAGE =================

        document.getElementById("ganResult").innerHTML =

            "<h3>Generated Synthetic Image</h3>" +

            "<img src='" +

            data.generated_image +

            "?t=" + new Date().getTime() +

            "' width='256' style='margin-top:10px; border-radius:10px;'>";

    })

    .catch(error => {

        console.error("Error:", error);

        alert("Generation failed");
    });
}