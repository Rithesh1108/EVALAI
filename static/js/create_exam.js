(function () {

    const list = document.getElementById("questionList");
    const template = document.getElementById("questionTemplate");
    const addBtn = document.getElementById("addQuestionBtn");
    const totalMarks = document.getElementById("totalMarks");

    let index = 0;

    function renumber() {

        const rows = list.querySelectorAll(".question-row");

        rows.forEach((row, i) => {

            row.querySelector(".q-number").textContent = i + 1;

        });

    }

    function recalcTotal() {

        let examTotal = 0;

        document.querySelectorAll(".question-row").forEach((row) => {

            const theoryInput = row.querySelector(
                'input[name="text_marks[]"]'
            );

            const diagramInput = row.querySelector(
                'input[name="diagram_marks[]"]'
            );

            const totalInput = row.querySelector(
                'input[name="total_marks[]"]'
            );

            const theory =
                parseFloat(theoryInput.value) || 0;

            const diagram =
                parseFloat(diagramInput.value) || 0;

            const questionTotal =
                theory + diagram;

            totalInput.value = questionTotal;

            examTotal += questionTotal;

        });

        totalMarks.textContent = examTotal;

    }

    function addQuestion() {

        const html = template.innerHTML
            .replaceAll("__NUM__", list.children.length + 1);

        const wrapper = document.createElement("div");

        wrapper.innerHTML = html.trim();

        const row = wrapper.firstElementChild;

        row.querySelector(".remove-question")
            .addEventListener("click", () => {

                row.remove();

                renumber();

                recalcTotal();

            });

        row.querySelector(
            'input[name="text_marks[]"]'
        ).addEventListener("input", recalcTotal);

        row.querySelector(
            'input[name="diagram_marks[]"]'
        ).addEventListener("input", recalcTotal);

        list.appendChild(row);

        index++;

        recalcTotal();

    }

    addBtn.addEventListener("click", addQuestion);

    addQuestion();

    document.getElementById("examForm")
        .addEventListener("submit", function (e) {

            if (list.children.length === 0) {

                e.preventDefault();

                alert("Please add at least one question.");

            }

        });

})();