function detectDisease() {

    let fileInput = document.getElementById("imageInput");

    let file = fileInput.files[0];

    if (!file) {
        alert("Please select an image first.");
        return;
    }

    // Check file size (maximum 15 MB)
    const maxSize = 15 * 1024 * 1024;

    if (file.size > maxSize) {
        alert("Image is too large. Please select an image smaller than 15 MB.");
        return;
    }

    let formData = new FormData();

    formData.append("file", file);

    // Display processing message
    document.getElementById("result").innerHTML =
        "<p>Analyzing image... Please wait.</p>";

    fetch("/predict", {
        method: "POST",
        body: formData
    })

    .then(async response => {

        let data;

        try {
            data = await response.json();
        } catch (error) {
            throw new Error(
                "The server returned an invalid response. Please try again."
            );
        }

        if (!response.ok) {
            throw new Error(
                data.error || "Prediction request failed. HTTP status: " + response.status
            );
        }

        return data;
    })

    .then(data => {

        if (data.error) {
            throw new Error(data.error);
        }

        // ================= SHOW PREDICTION =================

        document.getElementById("result").innerHTML =

            "<h2>Prediction: " + data.prediction + "</h2>" +

            "<h3>Confidence: " + data.confidence + "%</h3>";

        // ================= CLEAR OLD GAN IMAGE =================

        document.getElementById("ganResult").innerHTML = "";
    })

    .catch(error => {

        console.error("Prediction Error:", error);

        document.getElementById("result").innerHTML = "";

        alert(error.message || "Prediction failed. Please try again.");
    });
}


function generateImage() {

    // Display processing message
    document.getElementById("ganResult").innerHTML =
        "<p>Generating synthetic image... Please wait.</p>";

    fetch("/generate")

    .then(async response => {

        let data;

        try {
            data = await response.json();
        } catch (error) {
            throw new Error(
                "The server returned an invalid response."
            );
        }

        if (!response.ok) {
            throw new Error(
                data.error || "Image generation failed. HTTP status: " + response.status
            );
        }

        return data;
    })

    .then(data => {

        if (data.error) {
            throw new Error(data.error);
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

        console.error("Generation Error:", error);

        document.getElementById("ganResult").innerHTML = "";

        alert(error.message || "Generation failed. Please try again.");
    });
}