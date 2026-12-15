function openTab(evt, tab_name) {
  var i, tab_content;
  tab_content = document.getElementsByClassName("tab-content");
  const navEles = document.getElementsByClassName("nav-item");

  for (const navEle of navEles) {
    const navName = navEle.innerText;
    navEle.style.fontWeight =
      tab_name === navName.toLowerCase() ? "bold" : "unset";
  }
  for (i = 0; i < tab_content.length; i++) {
    tab_content[i].style.display = "none";
  }
  const targetTab = document.getElementById(tab_name);
  if (targetTab) {
    targetTab.style.display = "block";
    window.dispatchEvent(new Event("resize"));
  }
  if (evt && evt.currentTarget) {
    evt.currentTarget.className += " active";
  }
}

function toggleNav() {
  const navbar = document.getElementsByClassName("navbar")[0];
  const menuIcon = document.getElementById("menu-icon");
  const file_header = document.getElementById("file-header");
  if (!navbar || !menuIcon || !file_header) {
    return;
  }

  // Close the menu bar
  if (file_header.style.marginLeft == "10rem" || file_header.style.marginLeft == "") {
      navbar.style.marginLeft = "-10rem";
      file_header.style.marginLeft = 0;
      menuIcon.classList.add("icon-menu");
      menuIcon.classList.remove("icon-arrow-left");
  } else {
      navbar.style.marginLeft = 0;
      file_header.style.marginLeft = "10rem";
      menuIcon.classList.add("icon-arrow-left");
      menuIcon.classList.remove("icon-menu");
  }
}

function openScenarioBar(evt, bar_name, svg_path_name) {
  const scenario_bar = document.getElementById(bar_name);
  const scenario_bar_svg_path = document.getElementById(svg_path_name);
  if (!scenario_bar || !scenario_bar_svg_path) {
    return;
  }
  if (scenario_bar.style.display == "none" || scenario_bar.style.display == "") {
        scenario_bar.style.display = "block";
        scenario_bar_svg_path.setAttribute("d", "M12 8l-6 6 1.41 1.41L12 10.83l4.59 4.58L18 14z");
        window.dispatchEvent(new Event("resize"));
   } else {
        scenario_bar.style.display = "none";
        scenario_bar_svg_path.setAttribute("d", "M16.59 8.59L12 13.17 7.41 8.59 6 10l6 6 6-6z");
   }
}

function openModal(evt, modal_name) {
  const overlay = document.getElementsByClassName("overlay")[0];
  if (overlay) {
    overlay.style.display = "block";
  }
  const modal = document.getElementsByClassName(modal_name)[0];
  if (modal) {
    modal.style.display = "block";
    window.dispatchEvent(new Event("resize"));
  }
}

function closeModal(evt, modal_name) {
  const overlay = document.getElementsByClassName("overlay")[0];
  if (overlay) {
    overlay.style.display = "none";
  }
  const modal = document.getElementsByClassName(modal_name)[0];
  if (modal) {
    modal.style.display = "none";
  }
}

function triggerFileInput(evt) {
  const container = evt && evt.currentTarget;
  if (!container) {
    return;
  }
  const host = container.querySelector(".file-path-input, [data-root-id] > *");
  if (host && host.shadowRoot) {
    const input = host.shadowRoot.querySelector('input[type="file"]');
    if (input) {
      evt.preventDefault();
      input.click();
    }
  }
}
